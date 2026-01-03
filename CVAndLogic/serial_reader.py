import serial
import time

class SerialReader:
    def __init__(self, port, baud_rate=9600, timeout=1):
        self.ser = serial.Serial(port, baud_rate, timeout=timeout)
        time.sleep(2)

    def read_temperature(self):
        try:
            line = self.ser.readline().decode('utf-8').strip()
            if line:
                if "Temperature:" in line:
                    parts = line.split()
                    temp_str = parts[1]
                    return float(temp_str)
            return None
        except Exception as e:
            print(f"Serial read error: {e}")
            return None

    def close(self):
        self.ser.close()
