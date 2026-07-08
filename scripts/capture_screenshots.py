from __future__ import annotations

from pathlib import Path
from time import sleep

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCREENSHOTS_DIR = PROJECT_ROOT / "reports" / "screenshots"

DASHBOARD_URL = "http://localhost:8501"
API_DOCS_URL = "http://127.0.0.1:8000/docs"
VIEWPORT = {"width": 1440, "height": 1000}

DASHBOARD_SHOTS = [
    ("Executive Summary", "dashboard_executive_summary.png"),
    ("Demand Analytics", "dashboard_demand_analytics.png"),
    ("Forecasting Performance", "dashboard_forecasting_performance.png"),
    ("Model Diagnostics", "dashboard_model_diagnostics.png"),
    ("Fleet Allocation", "dashboard_fleet_allocation.png"),
    ("Route Intelligence", "dashboard_route_intelligence.png"),
    ("Limitations & Future Work", "dashboard_limitations_future_work.png"),
]


def ensure_output_dir() -> None:
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)


def wait_for_dashboard_ready(page) -> None:
    page.goto(DASHBOARD_URL, wait_until="domcontentloaded")
    page.wait_for_load_state("networkidle")
    page.get_by_text("RideIQ 2.0", exact=True).wait_for(timeout=30_000)
    page.get_by_role("radio", name="Executive Summary").wait_for(timeout=30_000)


def select_dashboard_page(page, page_name: str) -> None:
    nav_option = page.locator(
        '[data-testid="stSidebar"] [data-testid="stRadio"] label',
        has_text=page_name,
    )
    if nav_option.count() != 1:
        raise RuntimeError(f"Could not uniquely locate sidebar item: {page_name}")
    nav_option.click(force=True)
    page.locator("h1").filter(has_text=page_name).wait_for(timeout=30_000)
    page.wait_for_load_state("networkidle")
    sleep(0.75)


def capture_dashboard_screenshots(page) -> None:
    wait_for_dashboard_ready(page)
    for page_name, filename in DASHBOARD_SHOTS:
        select_dashboard_page(page, page_name)
        output_path = SCREENSHOTS_DIR / filename
        page.screenshot(path=str(output_path), full_page=True)
        print(f"Saved {output_path}")


def capture_api_docs(page) -> None:
    page.goto(API_DOCS_URL, wait_until="domcontentloaded")
    page.wait_for_load_state("networkidle")
    page.locator(".swagger-ui").wait_for(timeout=30_000)
    sleep(0.5)
    output_path = SCREENSHOTS_DIR / "api_swagger_docs.png"
    page.screenshot(path=str(output_path), full_page=True)
    print(f"Saved {output_path}")


def main() -> None:
    ensure_output_dir()

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        context = browser.new_context(viewport=VIEWPORT, device_scale_factor=1)

        dashboard_page = context.new_page()
        try:
            capture_dashboard_screenshots(dashboard_page)
        except PlaywrightTimeoutError as exc:
            raise RuntimeError(
                "Timed out while capturing dashboard screenshots. "
                "Confirm the Streamlit app is running at http://localhost:8501."
            ) from exc
        finally:
            dashboard_page.close()

        api_page = context.new_page()
        try:
            capture_api_docs(api_page)
        except PlaywrightTimeoutError as exc:
            raise RuntimeError(
                "Timed out while capturing API docs. "
                "Confirm the FastAPI docs are running at http://127.0.0.1:8000/docs."
            ) from exc
        finally:
            api_page.close()

        browser.close()


if __name__ == "__main__":
    main()
