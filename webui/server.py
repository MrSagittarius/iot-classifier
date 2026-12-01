# ========== IoT DASHBOARD SERVER ==========
# Simple local web server to view classified devices
# Run: python server.py
# Then open http://localhost:8080 in browser

import http.server
import socketserver
import os
import sys

PORT = 8069
DIR = os.path.dirname(__file__)

# Serve static files from this directory
class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIR, **kwargs)
    
    def log_message(self, format, *args):
        print(f"[IoT Dashboard] {args[0]} {args[1]} {args[2]}")

print(f"🌐 IoT Dashboard Server")
print(f"   Serving: {DIR}")
print(f"   URL: http://localhost:{PORT}")
print("   Press Ctrl+C to stop")

with socketserver.TCPServer(("0.0.0.0", PORT), Handler) as httpd:
    httpd.serve_forever()
