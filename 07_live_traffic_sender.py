"""
07_live_traffic_sender.py
Run this script on Laptop 2 (connected to the same Wi-Fi or Hotspot) to send
live network traffic bursts to Laptop 1's UnseenNet backend and see real-time
Autoencoder (64-32-16) predictions.

Usage on Laptop 2:
    python 07_live_traffic_sender.py http://10.12.21.83:8000
"""

import json
import sys
import urllib.request


DEFAULT_SERVER = "http://10.12.21.83:8000"


def send_burst(server_url: str, mode: str, count: int = 5) -> None:
    url = f"{server_url.rstrip('/')}/live/send?mode={mode}&count={count}"
    req = urllib.request.Request(url, method="POST")
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    threshold = data["threshold"]
    latest = data["flows"][:count]
    print(f"\n--- Sent {count} '{mode}' flow(s) to {server_url} (Threshold: {threshold:.6f} MSE) ---")
    for flow in latest:
        print(
            f"  {flow['id']:<8} | {flow['time']} | {flow['source']:<28} -> {flow['destination']:<22} "
            f"| Error: {flow['error']:.6f} | {flow['status']}"
        )


def main() -> None:
    server_url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SERVER
    print("=" * 68)
    print("UnseenNet — Live Wi-Fi / Hotspot Traffic Sender (Laptop 2 -> Laptop 1)")
    print(f"Target UnseenNet Backend: {server_url}")
    print("=" * 68)

    options = {
        "1": ("benign", "Normal Benign Traffic (5 flows)"),
        "2": ("ddos", "DDoS Attack Burst (5 flows)"),
        "3": ("dos_hulk", "DoS Hulk Attack Burst (5 flows)"),
        "4": ("dos_slowhttptest", "DoS Slowhttptest Attack Burst (5 flows)"),
        "5": ("dos_slowloris", "DoS Slowloris Attack Burst (5 flows)"),
        "6": ("portscan", "PortScan Attack Burst (5 flows)"),
        "7": ("heartbleed", "Heartbleed Attack Burst (5 flows)"),
    }

    while True:
        print("\nChoose traffic burst to send over Wi-Fi:")
        for key, (_, desc) in options.items():
            print(f"  [{key}] {desc}")
        print("  [q] Quit")
        choice = input("Select option: ").strip().lower()
        if choice == "q":
            break
        if choice in options:
            mode, _ = options[choice]
            try:
                send_burst(server_url, mode, count=5)
            except Exception as exc:
                print(f"Error connecting to {server_url}: {exc}")
        else:
            print("Invalid choice.")


if __name__ == "__main__":
    main()

