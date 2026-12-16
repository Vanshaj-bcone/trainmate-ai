"""Generate sample_docs/Employee Onboarding Training.pdf for testing."""
from pathlib import Path
import pymupdf

PAGES = [
    "Employee Onboarding Training\n\nWelcome to the company! This guide covers the essentials\nfor your first weeks: working hours, IT setup, and leave.",
    "Working Hours and IT Setup\n\nStandard working hours are 9:00 AM to 6:00 PM, Monday to Friday.\nYour laptop is issued by the IT desk on day one. Raise IT issues\nthrough the helpdesk portal under 'IT Support'.",
    "Leave Management\n\nTo apply for leave:\n1. Log in to the employee portal.\n2. Navigate to the Leave Management section.\n3. Select the appropriate leave type.\n4. Enter the required dates.\n5. Submit your request for approval.\n\nEmployees receive 20 days of annual leave per year.\nSick leave requires a medical certificate for absences over 2 days.",
]
pdf = pymupdf.open()
for text in PAGES:
    pdf.new_page().insert_text((72, 72), text, fontsize=11)
out = Path(__file__).parent / "Employee Onboarding Training.pdf"
pdf.save(out)
print("Wrote", out)
