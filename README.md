# Gesture-Canvas
A contactless drawing and object-interaction app using MediaPipe and OpenCV. Draw in the air with pinch gestures, control features using simple hand gestures, and detect colored objects with HSV tuning.
This application combines MediaPipe hand landmarks with classical image processing to create an interactive “air canvas.” Use a thumb–index pinch to draw on a persistent virtual canvas overlaid on the live camera feed. Perform simple gestures to clear the canvas, toggle color/object detection, and highlight detected objects. HSV trackbars allow live tuning of the color mask for robust object segmentation, and captured drawings can be saved to the shots/ folder.

The project demonstrates an end-to-end example of integrating ML-based landmark detection with real-time OpenCV processing to build an intuitive UI that requires no special hardware — only a webcam.
Features
Real-time hand tracking with MediaPipe.
Pinch-to-draw (thumb + index) on a persistent canvas.
Gesture commands:
Fist (0 fingers) → clear canvas
Two fingers → enable color detection
Open palm (5 fingers) → disable color detection
HSV trackbars for live color mask tuning.
Bounding box + center indicator for the largest detected colored object.
Save drawings (shots/ folder), change pen color/thickness, and toggle landmarks/mask.

Controls
Pinch (thumb+index) → draw
Fist → clear canvas
2 fingers → enable color detection
5 fingers → disable color detection
1/2/3 → change pen color (blue/green/red)
[ / ] → change pen thickness
c → clear canvas
s → save canvas to shots/
h → toggle landmark overlay
m → toggle mask window
q → quit
