from playwright.sync_api import sync_playwright
import time
import os

def capture():
    output_dir = os.path.dirname(__file__)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto("http://localhost:8501")
        print("Page loaded, waiting for render...")
        time.sleep(5)
        
        print("Taking shot_theory.png...")
        page.screenshot(path=os.path.join(output_dir, "shot_theory.png"))
        
        print("Clicking Live Dual Training...")
        page.get_by_text("Live Dual Training").click()
        time.sleep(2)
        print("Taking shot_training.png...")
        page.screenshot(path=os.path.join(output_dir, "shot_training.png"))
        
        print("Clicking Comparative Evaluation...")
        page.get_by_text("Comparative Evaluation").click()
        time.sleep(2)
        try:
            loc = page.locator("label").filter(has_text="Drop Text Stream")
            loc.click()
            time.sleep(2)
        except Exception as e:
            print("Could not click radio for missing stream:", e)
            
        print("Taking shot_evaluation.png...")
        page.screenshot(path=os.path.join(output_dir, "shot_evaluation.png"))
        print("Screenshots done!")
        browser.close()

if __name__ == "__main__":
    capture()
