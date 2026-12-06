"""
Phase 5 end-to-end browser check (run manually, not collected by pytest).

Drives the REAL running application in a headless Chrome/Chromium browser:
backend on http://127.0.0.1:8000 and frontend on http://127.0.0.1:5173 must both be running.
Every prediction shown in the browser is compared with a direct call to the same API,
which proves the page displays the real model output (nothing is hard-coded).

Usage (from the project root, with both servers running):
    pip install playwright
    python -m playwright install chromium      # once, or pass --chrome PATH
    python tests/e2e_browser_check.py [--chrome /path/to/chrome] [--skip-offline]

The "backend unavailable" check is done by blocking requests to the backend inside the
browser, so the real backend keeps running.
"""
import argparse
import json
import sys
import urllib.request

from playwright.sync_api import sync_playwright

FRONTEND = "http://127.0.0.1:5173/"
BACKEND = "http://127.0.0.1:8000"
results = []


def check(name, condition, info=""):
    results.append((name, bool(condition)))
    print(f"[{'PASS' if condition else 'FAIL'}] {name} {info}")


def api(path, body):
    request = urllib.request.Request(BACKEND + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(request))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chrome", help="path to a Chrome/Chromium executable")
    args = parser.parse_args()

    with sync_playwright() as p:
        launch = {"executable_path": args.chrome, "args": ["--no-sandbox"]} if args.chrome else {}
        browser = p.chromium.launch(**launch)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        console_errors = []
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: console_errors.append(str(e)))

        # --- Home, navigation, health -------------------------------------------------
        page.goto(FRONTEND)
        page.wait_for_selector(".health--connected", timeout=15000)
        check("Home page renders", page.locator("h1.hero__title").is_visible())
        check("Health indicator shows 'Backend connected'", "Backend connected" in page.inner_text(".health"))
        for label, heading in [("Crop Recommendation", "Crop Recommendation"), ("Yield Prediction", "Crop-Yield Prediction"),
                               ("Irrigation Guidance", "Irrigation Guidance"), ("Model Insights", "Model Insights"),
                               ("About", "Smart Agriculture Decision Support System")]:
            page.click(f"#main-navigation >> text={label}")
            page.wait_for_timeout(200)
            check(f"Navigation to {label}", heading in page.inner_text("main h1"))

        # --- Test 1: crop recommendation ----------------------------------------------
        page.goto(FRONTEND + "#/crop-recommendation")
        page.click("text=Use sample values")
        requests = []
        page.on("request", lambda r: requests.append(r.url) if "/api/crop-recommendation" in r.url else None)
        page.click("button[type=submit]")
        page.click("button[type=submit]", force=True, no_wait_after=True, timeout=2000) if page.is_enabled("button[type=submit]") else None
        page.wait_for_selector(".result-card", timeout=20000)
        shown_crop = page.inner_text(".result-card__crop").strip().lower()
        expected = api("/api/crop-recommendation", {"N": 90, "P": 42, "K": 43, "temperature": 20.9,
                                                    "humidity": 82, "ph": 6.5, "rainfall": 202.9})
        check("Crop result equals real API output", shown_crop == expected["recommended_crop"],
              f"(shown {shown_crop}, API {expected['recommended_crop']})")
        confidence = f"{round(expected['model_confidence'] * 1000) / 10}%"
        check("Model confidence displayed", confidence.replace(".0%", "%") in page.inner_text(".confidence") or confidence in page.inner_text(".confidence"), confidence)
        check("Only one request sent for a double click", len(requests) == 1, f"({len(requests)} requests)")
        page.screenshot(path="e2e_crop_result.png", full_page=True)

        # --- Test 2: yield prediction --------------------------------------------------
        page.goto(FRONTEND + "#/yield-prediction")
        page.click("text=Use sample values")
        page.click("button[type=submit]")
        check("Loading state shown", page.locator("button[type=submit][disabled]").count() == 1 or page.locator(".result-card").count() == 1)
        page.wait_for_selector(".result-card", timeout=30000)
        expected = api("/api/yield-prediction", {"crop": "Maize", "state": "Uttarakhand", "season": "Kharif", "area": 21193,
                                                 "annual_rainfall": 1378.9, "fertilizer": 3640109.68, "pesticide": 7841.41})
        shown_value = page.inner_text(".yield-figure__value").replace(",", "")
        check("Yield result equals real API output", abs(float(shown_value) - expected["predicted_yield"]) < 0.006,
              f"(shown {shown_value}, API {expected['predicted_yield']})")
        check("Unit is tonnes per hectare", page.inner_text(".yield-figure__unit") == "tonnes per hectare")
        check("Model used displayed", "Random Forest Regressor" in page.inner_text(".result-card"))
        check("Hilly-region status displayed", "Hilly region: Yes" in page.inner_text(".result-card"))
        page.screenshot(path="e2e_yield_result.png", full_page=True)

        # --- Test 3: irrigation guidance -----------------------------------------------
        page.goto(FRONTEND + "#/irrigation-guidance")
        page.click("text=Use sample values")
        page.click("button[type=submit]")
        page.wait_for_selector(".result-card", timeout=20000)
        expected = api("/api/irrigation-guidance", {"rainfall": 45, "temperature": 31, "humidity": 50, "crop": "maize"})
        card = page.inner_text(".result-card")
        check("Irrigation advice equals real API output", expected["irrigation_advice"].split(". ")[0] in card)
        check("Water demand level displayed", f"{expected['water_demand_level']} water demand" in card)
        check("All rules applied displayed", all(rule in card for rule in expected["rules_applied"]))
        check("Limitation note displayed", expected["note"] in card)
        page.screenshot(path="e2e_irrigation_result.png", full_page=True)

        # --- Test 4: invalid inputs ----------------------------------------------------
        page.goto(FRONTEND + "#/crop-recommendation")
        page.click("button[type=submit]")
        check("Empty crop form shows 7 required-field errors", page.locator(".field__error").count() == 7)
        page.click("text=Use sample values")
        page.fill("#ph", "15")
        page.click("button[type=submit]")
        check("Invalid pH rejected", "Soil pH must be at most 14." in page.inner_text("main"))

        page.goto(FRONTEND + "#/yield-prediction")
        page.click("button[type=submit]")
        check("Empty yield form shows 7 errors", page.locator(".field__error").count() == 7)
        page.click("text=Use sample values")
        page.fill("#area", "0")
        page.click("button[type=submit]")
        check("Area 0 rejected", "Cultivated area must be greater than 0." in page.inner_text("main"))

        # Unsupported category: alter the request on its way out so the REAL backend answers with HTTP 400.
        page.fill("#area", "21193")
        def tamper(route):
            body = json.loads(route.request.post_data)
            body["crop"] = "Dragonfruit"
            route.continue_(post_data=json.dumps(body))
        page.route("**/api/yield-prediction", tamper)
        page.click("button[type=submit]")
        page.wait_for_selector(".notice--error", timeout=20000)
        check("Backend 400 (unsupported crop) shown clearly", "Unsupported crop 'Dragonfruit'" in page.inner_text(".notice--error"))
        page.unroute("**/api/yield-prediction")

        page.goto(FRONTEND + "#/irrigation-guidance")
        page.fill("#rainfall", "10"); page.fill("#temperature", "30"); page.fill("#humidity", "120")
        page.click("button[type=submit]")
        check("Humidity 120 rejected", "Humidity must be at most 100." in page.inner_text("main"))

        # --- Model insights -------------------------------------------------------------
        page.goto(FRONTEND + "#/model-insights")
        image = page.locator(".matrix-figure img")
        image.scroll_into_view_if_needed()
        page.wait_for_function("document.querySelector('.matrix-figure img').complete")
        check("Confusion matrix image loads (2250 x 1950)", page.evaluate("document.querySelector('.matrix-figure img').naturalWidth") == 2250)
        page.click(".matrix-figure__button")
        check("Confusion matrix opens enlarged", page.locator("dialog.image-dialog[open]").count() == 1)
        page.click(".image-dialog__close")
        check("Comparison chart and table present", page.locator(".bar-row").count() == 12 + 7 and page.locator(".data-table tbody tr").count() == 6)

        # --- Test 5: backend unavailable (requests to the backend are blocked) -------------
        offline = browser.new_page(viewport={"width": 1440, "height": 900})
        offline.route(BACKEND + "/**", lambda route: route.abort())
        offline.goto(FRONTEND + "#/crop-recommendation")
        offline.wait_for_selector(".health--disconnected", timeout=15000)
        check("Health indicator shows 'Backend disconnected'", "Backend disconnected" in offline.inner_text(".health"))
        check("Start command shown when backend is down", "uvicorn backend.main:app" in offline.inner_text("main"))
        offline.click("text=Use sample values")
        offline.click("button[type=submit]")
        offline.wait_for_selector(".notice--error", timeout=15000)
        check("Prediction fails gracefully when backend is down", "Cannot reach the backend" in offline.inner_text(".notice--error"))
        offline.screenshot(path="e2e_backend_offline.png", full_page=True)
        offline.close()

        # --- Mobile layout ---------------------------------------------------------------
        mobile = browser.new_page(viewport={"width": 390, "height": 844})
        for route in ["", "#/crop-recommendation", "#/yield-prediction", "#/irrigation-guidance", "#/model-insights", "#/about"]:
            mobile.goto(FRONTEND + route)
            mobile.wait_for_timeout(300)
            width = mobile.evaluate("document.documentElement.scrollWidth")
            check(f"No horizontal overflow at 390 px: /{route}", width <= 390, f"(scrollWidth {width})")
        mobile.goto(FRONTEND)
        mobile.click(".navbar__toggle")
        mobile.click("#main-navigation >> text=Yield Prediction")
        mobile.wait_for_timeout(300)
        check("Mobile menu navigates", "Crop-Yield Prediction" in mobile.inner_text("main h1"))
        mobile.close()

        # Errors from the deliberately blocked/tampered requests are expected; anything else is not.
        unexpected = [e for e in console_errors if "Failed to load resource" not in e]
        check("No unexpected browser console errors", not unexpected, str(unexpected))
        browser.close()

    failed = [name for name, ok in results if not ok]
    print(f"\n{len(results) - len(failed)} passed, {len(failed)} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
