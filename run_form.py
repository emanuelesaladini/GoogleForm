from google_form_filler import fill_google_form_interactive

# Replace this with your actual Google Form URL
FORM_URL = "https://docs.google.com/forms/d/e/1FAIpQLSeKl1y5f0EGClMBQt8_wdnfcyBJtAXPFperuYsWm9U_D4OHNQ/viewform"

# headless=False lets you see the browser as it works
fill_google_form_interactive(
    form_url=FORM_URL,
    headless=False,
    auto_submit=True,   # change to True if you want it to click "Submit"
)

