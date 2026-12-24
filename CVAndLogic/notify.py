import threading
import time
import settings

class Notify:
    def __init__(self):
        self.client = None
        self.last_sent = 0.0
        self.sent_count = 0
        self.window_start = time.time()

        if all([settings.TWILIO_SID, settings.TWILIO_TOKEN,
                settings.TWILIO_FROM, settings.TWILIO_TO]):
            from twilio.rest import Client
            self.client = Client(settings.TWILIO_SID, settings.TWILIO_TOKEN)
            print(f"twilio ready, sending to {settings.TWILIO_TO}")
        else:
            print("no Twilio credentials so alerts print only")

    def allowed(self):
        now = time.time()
        if now - self.window_start > 86400:
            self.window_start = now
            self.sent_count = 0

        if self.sent_count >= settings.DAILY_SMS_CAP:
            return False, f'cap of {settings.DAILY_SMS_CAP} reched'
        waited = now - self.last_sent
        if waited < settings.ALERT_COOLDOWN_SECONDS:
            return False, f'cooldown, {settings.ALERT_COOLDOWN_SECONDS - waited:.0f}s left'

        return True, ''

    def send_alert(self, message):
        print(f"ALERT: {message}")
        if self.client is None:
            return

        a, b = self.allowed()
        if not a:
            print(f"sms suppressed: {b}")
            return

        self.last_sent = time.time()
        self.sent_count += 1
        threading.Thread(target=self.send, args=(message,), daemon=True).start()

    def send(self, message):
        try:
            self.client.messages.create(body=message, from_=settings.TWILIO_FROM, to=settings.TWILIO_TO)
            print("sms sent")
        except Exception as e:
            print(f"sms fail, printed: {type(e).__name__}: {e}")