# Product Manager’s Copilot

Product Manager’s Copilot is an interactive Streamlit application that analyzes product or platform reviews and transforms them into **tenure-aware, feature-level insights**.

Instead of treating every review equally, the system incorporates how long a user has been using the product. This helps distinguish between onboarding friction and long-term product issues, enabling product teams to make more informed, data-driven decisions.

---

## What the app does

Product Manager’s Copilot helps you:

- Upload customer reviews from a CSV file or paste reviews directly  
- Perform sentiment analysis on each review  
- Adjust sentiment predictions using user tenure  
- Compare **raw sentiment vs tenure-adjusted sentiment**  
- Break feedback down by product features/components  
- Identify pain points for new vs experienced users  
- Store predictions in a local SQLite database  

---

## Core idea

Traditional sentiment analysis treats all feedback equally. This project introduces a **tenure-aware modeling approach** that accounts for user experience level.

This enables product managers to answer:

- Are complaints driven by poor onboarding?  
- Do certain features improve with familiarity?  
- Which issues persist across all user stages?  
- What should be prioritized in the product roadmap?  

---

## Project structure

```text
budt751/
├── app.py                 # Streamlit app entrypoint
├── requirements.txt       # Dependencies
├── data.db                # SQLite database
├── assets/                # Static files and styles
├── data/                  # Input data
├── db/                    # Database utilities
├── ml/                    # Model and inference logic
└── ui/                    # Frontend components