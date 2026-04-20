from playwright.sync_api import sync_playwright
import time
import os

def capture():
    output_dir = os.path.dirname(__file__)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto("http://localhost:8501")
        time.sleep(5)
        
        # 1. Overview
        page.screenshot(path=os.path.join(output_dir, "shot_case_overview.png"))
        
        # 2. Theory
        page.click("text=📖 Theory")
        time.sleep(2)
        page.screenshot(path=os.path.join(output_dir, "shot_case_theory.png"))
        
        # 3. Implementation
        page.click("text=🔬 Implementation")
        time.sleep(2)
        page.screenshot(path=os.path.join(output_dir, "shot_case_impl.png"))

        browser.close()

if __name__ == "__main__":
    capture()
