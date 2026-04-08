import smtplib
from email.mime.text import MIMEText

def send_email_alert():
    sender = "your_email@gmail.com"
    password = "your_app_password"
    receiver = "receiver@gmail.com"

    msg = MIMEText("🚨 ALERT: Person detected in camera!")
    msg["Subject"] = "AI CCTV Alert"
    msg["From"] = sender
    msg["To"] = receiver

    try:
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(sender, password)
        server.send_message(msg)
        server.quit()
        print("Alert sent")
    except Exception as e:
        print("Email failed:", e)