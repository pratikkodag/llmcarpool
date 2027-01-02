"""The dashboard in a real browser, against a real server.

Needs Playwright (`pip install playwright`) and a Chromium-family browser:
either `playwright install chromium`, or an installed Edge or Chrome. Without
one the tests are skipped, unless LLMCARPOOL_REQUIRE_BROWSER is set, as it is
in CI, where a missing browser must fail instead.
"""

import json
import os

import httpx
import pytest

sync_api = pytest.importorskip("playwright.sync_api")

HOSTILE_NAME = '<img src=x onerror="window.__pwned=1"><b>bold</b> & "model"'


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        error = None
        for options in ({}, {"channel": "msedge"}, {"channel": "chrome"}):
            try:
                launched = p.chromium.launch(**options)
                break
            except Exception as exc:  # no such browser on this machine
                error = exc
        else:
            if os.environ.get("LLMCARPOOL_REQUIRE_BROWSER"):
                raise error
            pytest.skip("no Chromium-family browser available")
        yield launched
        launched.close()


@pytest.fixture
def open_page(browser):
    """Open the dashboard; fails the test on any JavaScript error in the page."""
    contexts, problems = [], []

    def open_(url, tab="overview", **context_options):
        context = browser.new_context(accept_downloads=True, **context_options)
        contexts.append(context)
        page = context.new_page()
        page.on("pageerror", lambda exc: problems.append(f"page error: {exc}"))
        page.on(
            "console",
            lambda msg: (
                problems.append(f"console: {msg.text}")
                if msg.type == "error" and "Failed to load resource" not in msg.text
                else None
            ),
        )
        page.goto(f"{url}/#{tab}")
        page.wait_for_function("document.getElementById('model').textContent !== ''")
        return page

    yield open_
    for context in contexts:
        context.close()
    assert problems == []


def load(server, requests=3, max_tokens=4):
    """Run a small load test through the API and wait for it to finish."""
    r = httpx.post(
        f"{server.url}/api/loadtest", json={"requests": requests, "max_tokens": max_tokens}, timeout=120
    )
    assert r.status_code == 200
    return r.json()


def tile(page, label):
    return page.locator("#tiles .tile", has_text=label).first


# ---- Overview


def test_fresh_overview_shows_every_section(start_server, open_page):
    server = start_server(max_slots=3)
    page = open_page(server.url)

    assert page.title() == "llmcarpool"
    assert page.inner_text("#model") == "HuggingFaceTB/SmolLM2-135M-Instruct"
    assert "Running for" in page.inner_text("#status")
    assert page.locator("#tiles .tile").count() == 10
    assert page.locator("#tiles .tile.hero").count() == 1
    for chart in ("chartTokens", "chartQueue", "chartStep", "chartMem", "chartCpu"):
        assert page.locator(f"#{chart} svg path").count() >= 1, chart
    # Two series need a legend; one series does not.
    assert page.locator("#chartQueue .legend span").all_inner_texts() == ["Running", "Waiting"]
    assert page.locator("#chartTokens .legend span").count() == 0
    # Charts that need finished requests say so instead of drawing nothing.
    assert "No finished requests" in page.inner_text("#breakdown")
    assert "No finished requests" in page.inner_text("#chartTtft")

    assert page.locator("#slots .slot").count() == 3
    assert page.locator("#slots .slot.idle").count() == 3
    assert tile(page, "Requests meeting targets").locator(".value").inner_text() == "–"
    assert "No targets set" in tile(page, "Requests meeting targets").inner_text()
    assert "estimated" in tile(page, "Compute").inner_text().lower()
    assert tile(page, "Memory").locator(".value").inner_text().endswith("MB")


def test_overview_after_traffic(start_server, open_page):
    server = start_server(max_slots=2)
    load(server, requests=3, max_tokens=4)
    page = open_page(server.url)
    page.wait_for_function("document.querySelectorAll('#breakdown .seg-bar div').length > 0", timeout=10_000)

    finished = tile(page, "Requests finished")
    assert finished.locator(".value").inner_text() == "3"
    assert "12 tokens generated" in finished.inner_text()
    # The time split names its three parts and the histogram has at least one bar.
    assert page.locator("#breakdown .legend span").all_inner_texts() == [
        "Waiting for a slot",
        "Reading the prompt",
        "Generating",
    ]
    assert page.locator("#chartTtft g.bar path").count() >= 1
    assert "3 requests" in page.inner_text("#chartTtft")
    assert page.locator("#slots .slot.idle").count() == 2  # everything has drained


def test_busy_slots_show_progress_and_source(start_server, open_page):
    server = start_server(max_slots=2)
    page = open_page(server.url)
    import threading

    threading.Thread(target=lambda: load(server, requests=2, max_tokens=200), daemon=True).start()
    page.wait_for_function(
        "document.querySelectorAll('#slots .slot:not(.idle)').length === 2", timeout=30_000
    )
    busy = page.locator("#slots .slot:not(.idle)").first
    assert busy.locator(".req").inner_text().startswith("req-")
    assert busy.locator(".tag").inner_text() == "Load test"
    assert "/ " in busy.locator(".sub").inner_text()
    assert tile(page, "Running").locator(".value").inner_text().startswith("2")
    for req in list(server.engine.running):
        req.cancel()  # do not wait for 400 tokens
    page.wait_for_function("document.querySelectorAll('#slots .slot.idle').length === 2", timeout=30_000)


def test_time_range_and_source_filters(start_server, open_page):
    server = start_server()
    page = open_page(server.url)
    assert page.get_attribute("#range button[data-w='300']", "aria-pressed") == "true"
    with page.expect_request(lambda r: "window=60" in r.url, timeout=5_000):
        page.click("#range button[data-w='60']")
    assert page.get_attribute("#range button[data-w='60']", "aria-pressed") == "true"
    assert page.get_attribute("#range button[data-w='300']", "aria-pressed") == "false"

    with page.expect_request(lambda r: "source=loadtest" in r.url, timeout=5_000):
        page.click("#source button[data-s='loadtest']")
    assert page.get_attribute("#source button[data-s='loadtest']", "aria-pressed") == "true"
    page.wait_for_function(
        "document.querySelector('#chartTokens .sub').textContent.includes('load test requests only')"
    )
    with page.expect_request(lambda r: "api/stats" in r.url and "source=" not in r.url, timeout=5_000):
        page.click("#source button[data-s='']")


def test_chart_table_view_lists_every_second(start_server, open_page):
    server = start_server()
    page = open_page(server.url)
    assert page.locator("#chartTokens table").count() == 0
    page.click("#chartTokens summary")
    page.wait_for_selector("#chartTokens table tr")
    assert page.locator("#chartTokens table tr").count() == 301  # header + 300 seconds
    page.click("#chartQueue summary")
    page.wait_for_selector("#chartQueue table tr")
    assert page.locator("#chartQueue table tr").first.locator("th").all_inner_texts() == [
        "Time",
        "Running",
        "Waiting",
    ]


def test_chart_tooltip_by_mouse_and_keyboard(start_server, open_page):
    server = start_server()
    page = open_page(server.url)
    tip = page.locator("#chartQueue .tip")
    assert not tip.is_visible()

    page.hover("#chartQueue svg")
    tip.wait_for(state="visible")
    # One readout lists every series at that moment.
    assert tip.locator(".row").count() == 2
    assert "Running" in tip.inner_text() and "Waiting" in tip.inner_text()

    page.mouse.move(0, 0)
    tip.wait_for(state="hidden")
    page.focus("#chartQueue svg")
    page.keyboard.press("ArrowLeft")
    tip.wait_for(state="visible")
    first = tip.locator(".when").inner_text()
    page.keyboard.press("ArrowLeft")
    page.wait_for_function(
        "t => document.querySelector('#chartQueue .tip .when').textContent !== t", arg=first
    )
    page.keyboard.press("Escape")
    tip.wait_for(state="hidden")


def test_histogram_bar_tooltip(start_server, open_page):
    server = start_server(max_slots=2)
    load(server)
    page = open_page(server.url)
    page.wait_for_selector("#chartTtft g.bar path")
    bar = page.locator("#chartTtft g.bar", has=page.locator("path")).first
    bar.hover()
    tip = page.locator("#chartTtft .tip")
    tip.wait_for(state="visible")
    assert "request" in tip.inner_text() and " to " in tip.inner_text()
    assert "request" in bar.get_attribute("aria-label")


# ---- Tabs


def test_tabs_switch_panels_and_follow_the_address(start_server, open_page):
    server = start_server()
    page = open_page(server.url)
    assert page.is_visible("#tab-overview") and not page.is_visible("#tab-requests")
    page.click("#tabs button[data-tab='requests']")
    assert page.is_visible("#tab-requests") and not page.is_visible("#tab-overview")
    assert page.url.endswith("#requests")
    assert page.get_attribute("#tabs button[data-tab='requests']", "aria-selected") == "true"
    # The range and source filters belong to the data views only.
    assert page.is_visible("#filters")
    page.click("#tabs button[data-tab='settings']")
    assert not page.is_visible("#filters")
    # Arrow keys move between tabs.
    page.focus("#tabs button[data-tab='settings']")
    page.keyboard.press("ArrowLeft")
    assert page.is_visible("#tab-playground")
    # Opening a link to a tab lands on it.
    other = open_page(server.url, tab="settings")
    assert other.is_visible("#tab-settings") and not other.is_visible("#tab-overview")


# ---- Requests


def test_requests_table_detail_and_filters(start_server, open_page):
    server = start_server(max_slots=2)
    load(server, requests=3, max_tokens=4)
    httpx.post(f"{server.url}/v1/completions", json={"prompt": "The sea is", "max_tokens": 3}, timeout=60)
    page = open_page(server.url, tab="requests")
    page.wait_for_function("document.querySelectorAll('#requests tbody tr').length === 4", timeout=10_000)

    headers = page.locator("#requests thead th").all_inner_texts()
    assert headers[:4] == ["Request", "Source", "Finished", "Prompt tokens"] and headers[-1] == "Targets"
    sources = page.locator("#requests tbody tr td:nth-child(2)").all_inner_texts()
    assert sorted(sources) == ["API", "Load test", "Load test", "Load test"]
    assert "4 of the last 4 requests" in page.inner_text("#reqCount")

    # Selecting a row opens its timeline, and the keyboard works too.
    assert not page.is_visible("#detail")
    row = page.locator("#requests tbody tr").nth(1)
    row.focus()
    page.keyboard.press("Enter")
    page.wait_for_selector("#detail h2")
    rid = page.locator("#requests tbody tr[aria-selected='true'] td").first.inner_text()
    assert page.inner_text("#detail h2") == f"Request {rid}"
    assert page.locator("#detail .timeline div").count() >= 1
    detail = page.inner_text("#detail")
    for label in ("Time to first token", "Generation speed", "Ended by", "Targets"):
        assert label in detail
    # Each name sits with its own value.
    pairs = {
        d.locator("dt").inner_text(): d.locator("dd").inner_text()
        for d in page.locator("#detail dl.facts > div").all()
    }
    assert pairs["Source"] in ("API", "Load test") and pairs["Targets"] == "No targets set"
    page.click("#detailClose")
    assert not page.is_visible("#detail")

    page.select_option("#reqFilterReason", "length")
    page.wait_for_function("document.querySelectorAll('#requests tbody tr').length >= 3")
    page.select_option("#reqFilterReason", "cancelled")
    page.wait_for_function("document.getElementById('requests').textContent.includes('No requests match')")
    page.select_option("#reqFilterReason", "")
    page.fill("#reqSearch", rid)
    page.wait_for_function("document.querySelectorAll('#requests tbody tr').length === 1")

    # The source filter narrows the table as well.
    page.fill("#reqSearch", "")
    page.click("#source button[data-s='api']")
    page.wait_for_function("document.querySelectorAll('#requests tbody tr').length === 1", timeout=10_000)
    assert "api only" in page.inner_text("#reqCount")


def test_targets_mark_requests_met_or_missed(start_server, open_page):
    server = start_server(max_slots=2)
    load(server, requests=2, max_tokens=4)
    page = open_page(server.url, tab="settings")
    page.wait_for_selector("#tunables .tunable")
    page.fill("#targetTtft", "0.000001")  # nothing can be this fast
    page.click("#saveTargets")
    page.wait_for_function("document.getElementById('targetsMsg').textContent === 'Targets saved.'")
    assert server.engine.metrics.targets["ttft_s"] == pytest.approx(0.000001)

    page.click("#tabs button[data-tab='requests']")
    page.wait_for_function(
        "document.querySelectorAll('#requests tbody tr .mark').length === 2", timeout=10_000
    )
    assert set(page.locator("#requests tbody tr td:last-child").all_inner_texts()) == {"Missed"}
    page.check("#reqFilterMissed")
    assert page.locator("#requests tbody tr").count() == 2

    page.click("#tabs button[data-tab='overview']")
    page.wait_for_function("document.querySelector('#tiles').textContent.includes('0 of 2 recent requests')")
    assert tile(page, "Requests meeting targets").locator(".value").inner_text() == "0%"

    page.click("#tabs button[data-tab='settings']")
    page.fill("#targetTtft", "")
    page.click("#saveTargets")
    page.wait_for_function("document.getElementById('targetsMsg').textContent === 'Targets cleared.'")
    assert server.engine.metrics.targets == {"ttft_s": None, "tokens_per_s": None}


def test_reloading_settings_keeps_what_was_typed(start_server, open_page):
    """Coming back to the tab reloads the saved values; it must not wipe an unsaved edit."""
    server = start_server(max_slots=3)
    page = open_page(server.url, tab="settings")
    page.wait_for_selector("#tunables .tunable")
    page.fill("#targetSpeed", "25")
    page.fill("#tunables input[type=number][data-for='max_active']", "2")
    # Hold the reload back, so it lands after the tab is showing again.
    page.route("**/api/targets", lambda route: (page.wait_for_timeout(400), route.continue_()))
    page.click("#tabs button[data-tab='overview']")
    page.click("#tabs button[data-tab='settings']")
    page.wait_for_timeout(1200)
    assert page.input_value("#targetSpeed") == "25"
    assert page.locator("#tunables input[type=range][data-name='max_active']").input_value() == "2"
    assert page.inner_text("#configCount") == "1 unsaved change"
    assert server.engine.metrics.targets["tokens_per_s"] is None  # still unsaved


# ---- Settings


def test_settings_change_the_engine(start_server, open_page):
    server = start_server(max_slots=3)
    page = open_page(server.url, tab="settings")
    page.wait_for_selector("#tunables .tunable")
    assert page.locator("#tunables .tunable").count() == 3
    slider = page.locator("#tunables input[type=range][data-name='max_active']")
    assert (slider.get_attribute("min"), slider.get_attribute("max"), slider.input_value()) == ("1", "3", "3")

    block = page.locator("#tunables .tunable", has=page.locator("input[type=range][data-name='max_active']"))
    assert block.locator(".now").inner_text() == "3 requests at a time"
    assert block.locator(".note").inner_text() == "In effect now."
    # Nothing to apply until something changes.
    assert page.is_disabled("#applyConfig") and not page.is_visible("#discardConfig")
    assert page.inner_text("#configCount") == "No unsaved changes"

    block.locator("button.step", has_text="−").click()
    assert slider.input_value() == "2"
    assert "changed" in block.get_attribute("class")
    assert block.locator(".note").inner_text() == "Currently 3. Not applied yet."
    assert page.inner_text("#configCount") == "1 unsaved change"
    block.locator("button.undo").click()
    assert slider.input_value() == "3" and page.is_disabled("#applyConfig")

    prefill = page.locator("#tunables input[type=range][data-name='max_prefill_tokens']")
    before = prefill.input_value()
    page.fill("#tunables input[type=number][data-for='max_prefill_tokens']", "7")
    assert prefill.input_value() == "7" and page.inner_text("#configCount") == "1 unsaved change"
    page.click("#discardConfig")
    assert prefill.input_value() == before
    assert page.inner_text("#configMsg") == "Changes discarded." and page.is_disabled("#applyConfig")

    page.fill("#tunables input[type=number][data-for='max_active']", "1")
    assert slider.input_value() == "1"  # the number box and the slider move together
    assert block.locator(".now").inner_text() == "1 request at a time"
    page.click("#applyConfig")
    page.wait_for_function("document.getElementById('configMsg').textContent.startsWith('Applied')")
    assert "requests generated in parallel set to 1" in page.inner_text("#configMsg")
    load(server, requests=1, max_tokens=2)  # a step applies the pending change
    assert server.engine.max_active == 1

    page.click("#tabs button[data-tab='overview']")
    page.wait_for_function(
        "document.getElementById('slotsSub').textContent.includes('switched off')", timeout=10_000
    )
    assert "2 switched off" in page.inner_text("#slotsSub")
    assert "of 1 slots" in tile(page, "Running").inner_text()


def test_server_facts_pair_each_name_with_its_value(start_server, open_page):
    server = start_server(max_slots=3)
    page = open_page(server.url, tab="settings")
    page.wait_for_selector("#facts > div")
    pairs = {
        d.locator("dt").inner_text(): d.locator("dd").inner_text() for d in page.locator("#facts > div").all()
    }
    assert pairs["Model"] == "HuggingFaceTB/SmolLM2-135M-Instruct"
    assert pairs["Device"] == "cpu" and pairs["Slots"] == "3"
    assert pairs["Parameters"].endswith("M") and pairs["Context per request"] == "128 tokens"
    assert set(pairs) == {
        "Model", "Parameters", "Device", "Precision", "Slots", "Context per request",
        "Cache reserved", "Version", "Running for",
    }  # fmt: skip


def test_load_test_button(start_server, open_page):
    server = start_server(max_slots=2)
    page = open_page(server.url, tab="settings")
    page.fill("#loadN", "3")
    page.fill("#loadT", "4")
    page.click("#loadBtn")
    page.wait_for_function(
        "document.getElementById('loadResult').textContent.includes('3 requests finished')", timeout=90_000
    )
    assert page.is_enabled("#loadBtn") and page.inner_text("#loadBtn") == "Run load test"
    assert server.engine.metrics.snapshot()["totals"]["by_source"] == {"loadtest": 3}


# ---- Playground


def test_playground_streams_an_answer_and_tags_its_source(start_server, open_page):
    server = start_server(max_slots=2)
    page = open_page(server.url, tab="playground")
    page.fill("#pgPrompt", "Name one colour.")
    page.fill("#pgMax", "12")
    page.click("#pgSend")
    page.wait_for_function(
        "document.getElementById('pgStats').textContent.startsWith('First token after')", timeout=60_000
    )
    assert page.inner_text("#pgOut").strip()
    stats = page.inner_text("#pgStats")
    assert "tokens in" in stats and "Ended by:" in stats
    assert page.is_enabled("#pgSend") and not page.is_visible("#pgStop")
    assert server.engine.metrics.snapshot()["totals"]["by_source"] == {"dashboard": 1}

    page.fill("#pgPrompt", "   ")
    page.click("#pgSend")
    assert page.inner_text("#pgStats") == "Type a prompt first."


def test_playground_reports_a_rejected_request(start_server, open_page):
    server = start_server(max_slots=1, max_ctx=32)
    page = open_page(server.url, tab="playground")
    page.fill("#pgPrompt", "word " * 200)
    page.click("#pgSend")
    page.wait_for_function(
        "document.getElementById('pgStats').textContent.startsWith('Could not get an answer')"
    )
    assert "context limit" in page.inner_text("#pgStats")
    assert page.is_enabled("#pgSend")


# ---- Whole page


def test_export_downloads_the_current_data(start_server, open_page, tmp_path):
    server = start_server(max_slots=2)
    load(server, requests=2, max_tokens=3)
    page = open_page(server.url)
    with page.expect_download() as download:
        page.click("#export")
    path = tmp_path / "export.json"
    download.value.save_as(path)
    assert download.value.suggested_filename.startswith("llmcarpool-")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["totals"]["requests"] == 2 and len(data["requests"]) == 2
    assert {"server", "summary", "series", "targets", "system"} <= set(data)


def test_model_name_is_shown_as_text_not_markup(start_server, open_page):
    server = start_server(model_name=HOSTILE_NAME)
    page = open_page(server.url, tab="settings")
    assert page.inner_text("#model") == HOSTILE_NAME
    page.wait_for_selector("#facts > div")
    assert page.locator("#facts dd").first.inner_text() == HOSTILE_NAME
    assert page.locator("#model img, #model b, #facts img, #facts b").count() == 0
    assert page.evaluate("window.__pwned") is None


def test_model_output_in_the_playground_is_shown_as_text(start_server, open_page):
    server = start_server(max_slots=1)
    page = open_page(server.url, tab="playground")
    page.fill("#pgPrompt", "Repeat exactly: <b>bold</b>")
    page.fill("#pgMax", "16")
    page.click("#pgSend")
    page.wait_for_function(
        "document.getElementById('pgStats').textContent.startsWith('First token after')", timeout=60_000
    )
    assert page.locator("#pgOut *").count() == 0  # whatever the model wrote is plain text


def test_lost_connection_is_shown_and_keeps_the_last_frame(start_server, open_page):
    server = start_server()
    page = open_page(server.url)
    page.wait_for_selector("#tiles .tile")
    tiles_before = page.locator("#tiles .tile").count()
    server.stop()
    page.wait_for_function(
        "document.getElementById('status').textContent.includes('Not responding')", timeout=15_000
    )
    assert "stale" in page.get_attribute("#root", "class")
    assert page.locator("#tiles .tile").count() == tiles_before
    assert page.locator("#chartTokens svg").count() == 1


@pytest.mark.parametrize("scheme, background", [("light", "rgb(249, 249, 249)"), ("dark", "rgb(11, 11, 11)")])
def test_colour_scheme_follows_the_system(start_server, open_page, scheme, background):
    server = start_server()
    page = open_page(server.url, color_scheme=scheme)
    assert page.evaluate("getComputedStyle(document.body).backgroundColor") == background


@pytest.mark.parametrize("width", [390, 768, 1280])
@pytest.mark.parametrize("tab", ["overview", "requests", "playground", "settings"])
def test_no_sideways_scrolling(start_server, open_page, width, tab):
    server = start_server(max_slots=8)
    load(server, requests=2, max_tokens=3)
    page = open_page(server.url, tab=tab, viewport={"width": width, "height": 900})
    page.wait_for_timeout(1200)
    overflow = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
    assert overflow <= 0, f"the {tab} tab is {overflow}px wider than a {width}px screen"
