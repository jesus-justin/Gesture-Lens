# Troubleshooting

## No camera feed
- Close other apps using the webcam.
- Reconnect the camera if it is external.

## Stream fails to load
- Make sure the server is running: `python src\web_app.py`
- Check the terminal for errors.

## Model download fails
- Check your internet connection.
- Delete `src/models/hand_landmarker.task` and start again.
