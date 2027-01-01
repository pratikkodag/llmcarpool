"""The dashboard in a real browser, against a real server.

Needs Playwright (`pip install playwright`) and a Chromium-family browser:
either `playwright install chromium`, or an installed Edge or Chrome. Without
one the tests are skipped, unless LLMCARPOOL_REQUIRE_BROWSER is set, as it is
in CI, where a missing browser must fail instead.
"""

import os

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

    def open_(url, **context_options):
        context = browser.new_context(**context_options)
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
        page.goto(url)
        page.wait_for_selector("#tiles .tile")
        return page

    yield open_
    for context in contexts:
        context.close()
    assert problems == []


def test_fresh_dashboard_shows_every_section(start_server, open_page):
    server = start_server(max_slots=3)
    page = open_page(server.url)

    assert page.title() == "llmcarpool"
    assert page.inner_text("#model") == "HuggingFaceTB/SmolLM2-135M-Instruct"
    assert "Running for" in page.inner_text("#status")
    assert page.locator("#tiles .tile").count() == 7
    assert page.locator("#tiles .tile.hero").count() == 1
    for chart in ("chartTokens", "chartQueue", "chartStep"):
        assert page.locator(f"#{chart} svg path").count() >= 1, chart
    # Two series need a legend; one series does not.
    assert page.locator("#chartQueue .legend span").all_inner_texts() == ["Running", "Waiting"]
    assert page.locator("#chartTokens .legend span").count() == 0

    assert page.locator("#slots .slot").count() == 3
    assert page.locator("#slots .slot.idle").count() == 3
    assert "No requests yet" in page.inner_text("#requests")
    chips = page.inner_text("#chips")
    assert "Slots 3" in chips and "Device cpu" in chips


def test_load_test_button_updates_the_page(start_server, open_page):
    server = start_server(max_slots=2)
    page = open_page(server.url)

    page.fill("#loadN", "3")
    page.fill("#loadT", "4")
    page.click("#loadBtn")
    page.wait_for_function(
        "document.getElementById('loadResult').textContent.includes('3 requests finished')", timeout=90_000
    )
    assert page.is_enabled("#loadBtn") and page.inner_text("#loadBtn") == "Run load test"

    # The next refresh shows the three requests and the new totals.
    page.wait_for_function("document.querySelectorAll('#requests table tr').length === 4", timeout=10_000)
    rows = page.locator("#requests table tr")
    assert rows.nth(0).locator("th").all_inner_texts()[:4] == [
        "Request",
        "Finished",
        "Prompt tokens",
        "Output tokens",
    ]
    for i in (1, 2, 3):
        cells = rows.nth(i).locator("td").all_inner_texts()
        assert cells[3] == "4" and cells[-1] == "Token limit"
    finished = page.locator("#tiles .tile", has_text="Requests finished")
    assert finished.locator(".value").inner_text() == "3"
    assert "12 tokens generated" in finished.inner_text()
    assert page.locator("#slots .slot.idle").count() == 2  # everything has drained


def test_busy_slots_show_progress(start_server, open_page):
    server = start_server(max_slots=2)
    page = open_page(server.url)
    page.fill("#loadN", "2")
    page.fill("#loadT", "200")
    page.click("#loadBtn")
    page.wait_for_function(
        "document.querySelectorAll('#slots .slot:not(.idle)').length === 2", timeout=30_000
    )
    busy = page.locator("#slots .slot:not(.idle)").first
    assert busy.locator(".req").inner_text().startswith("req-")
    assert "/ " in busy.locator(".sub").inner_text()
    assert (
        page.locator("#tiles .tile", has_text="Running").first.locator(".value").inner_text().startswith("2")
    )
    for req in list(server.engine.running):
        req.cancel()  # do not wait for 400 tokens
    page.wait_for_function("!document.getElementById('loadBtn').disabled", timeout=30_000)


def test_time_range_buttons(start_server, open_page):
    server = start_server()
    page = open_page(server.url)
    assert page.get_attribute("#range button[data-w='300']", "aria-pressed") == "true"
    with page.expect_request(lambda r: "api/stats?window=60" in r.url, timeout=5_000):
        page.click("#range button[data-w='60']")
    assert page.get_attribute("#range button[data-w='60']", "aria-pressed") == "true"
    assert page.get_attribute("#range button[data-w='300']", "aria-pressed") == "false"


def test_chart_table_view_lists_every_second(start_server, open_page):
    server = start_server()
    page = open_page(server.url)
    assert page.locator("#chartTokens table").count() == 0
    page.click("#chartTokens summary")
    page.wait_for_selector("#chartTokens table tr")
    assert page.locator("#chartTokens table tr").count() == 301  # header + 300 seconds
    assert page.locator("#chartQueue summary").inner_text() == "Show as table"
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


def test_model_name_is_shown_as_text_not_markup(start_server, open_page):
    server = start_server(model_name=HOSTILE_NAME)
    page = open_page(server.url)
    assert page.inner_text("#model") == HOSTILE_NAME
    assert page.locator("#model img, #model b").count() == 0
    assert page.evaluate("window.__pwned") is None


def test_lost_connection_is_shown_and_keeps_the_last_frame(start_server, open_page):
    server = start_server()
    page = open_page(server.url)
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
def test_no_sideways_scrolling(start_server, open_page, width):
    server = start_server(max_slots=8)
    page = open_page(server.url, viewport={"width": width, "height": 900})
    page.wait_for_selector("#chartStep svg")
    overflow = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
    assert overflow <= 0, f"page is {overflow}px wider than a {width}px screen"
