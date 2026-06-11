from flask import Flask
app = Flask(__name__)

@app.route("/test")
def test():
    return "Hello!"

if __name__ == "__main__":
    print("Starting minimal Flask app...")
    app.run(host="0.0.0.0", port=5001)
    print("Flask exited!")  # This line should NOT print if Flask is working
