# User guide — Sign ⇄ Text

The app translates between American Sign Language (ASL) and English. It runs in the browser; you install
nothing. Use Chrome, Edge or Safari.

## Opening the app

Open the address your administrator gave you (with the default setup: **http://localhost:7860**). You land on
the **Home** screen.

- The pill at the top right shows the state of the translator: *Loading the model* (yellow, wait about 20 seconds),
  *Model ready* (green), *Loading failed* or *Server unreachable* (red, see Problems below).
- The button next to it switches the interface between **中文** and **English**.
- Move between screens with the tab bar at the bottom (on a wide window: the rail on the left), or with the
  two large cards on the Home screen.

| Screen | Use it to |
|---|---|
| Home | choose a direction |
| Sign to text (teal) | turn signing into an English sentence |
| Text to sign (orange) | turn an English sentence into signing |

## Use case 1 — Sign to text

### 1a. Record with the camera

1. Open **Sign to text**. The browser asks for permission to use the camera: choose **Allow**. You see yourself
   on the screen (mirrored).
2. Stand or sit so that your **upper body and both hands** are inside the picture.
3. Press the **round red button**. The badge at the top left counts the seconds.
4. Sign one sentence (at least 1 second; only the first 60 seconds are read).
5. Press the button again (it now shows a square) to stop. A spinner shows while the server works, usually
   1 to 3 seconds.
6. The English sentence appears under **Translation** and is read aloud.

### 1b. Upload a video

1. Open **Sign to text** and press **Upload video**.
2. Choose a video file (mp4, mov or webm; one signer, upper body visible, at most 300 MB; only the first 60 seconds are read).
3. The video plays on the screen with the detected keypoints drawn over it, and the sentence appears under
   **Translation**.

### Options on this screen

| Control | Effect |
|---|---|
| **Turn camera off / on** (top right of the picture) | stops or restarts the camera. It also stops when you leave the screen. |
| **Show keypoints** | draws the detected body and hand points over the video |
| **🔊** | reads the sentence aloud again |
| **Read the translation aloud** | untick to keep the app silent |

The line under the sentence reports how many frames were read and in how many of them each hand was found. If
it says that no hands were found, record again with your hands inside the picture.

## Use case 2 — Text to sign

### 2a. Type a sentence

1. Open **Text to sign**.
2. Type an English sentence (at most 60 words) in the box, or press one of the example sentences.
3. Press **Sign it**. After 1 to 2 seconds the character signs the sentence.

### 2b. Dictate a sentence

1. Press **🎤 Speak** and allow the microphone.
2. Say the sentence in English. The words appear in the box; signing is generated when you stop speaking.
3. If nothing was heard the app says so: press the button and try again, or type the sentence.

### Options on this screen

| Control | Effect |
|---|---|
| **⏸ / ▶** | pause and resume |
| **Generate again** | generates the sentence once more (each generation is a little different) |
| **0.5× / 0.75× / 1×** | playback speed |
| **Character / Skeleton** | the drawn character, or the raw generated keypoints |
| **Signing pace** (fast / normal / slow) | how long the signer takes for the sentence; applies to the next generation |

Under the character, each word of your sentence is shown as a chip. A **green** chip means the app knows a
recorded sign for that word and used it; a grey chip means the word was generated without one.

## Problems

| What you see | What to do |
|---|---|
| The page does not open, or the status shows "Server unreachable" | The connection to the server dropped. Reconnect (administrators: the SSH tunnel) and reload. |
| Status stays "Loading the model" for more than a minute, or shows "Loading failed" | Tell the administrator; the model could not be loaded. |
| "Cannot use the camera" | Allow the camera for this page in the browser's site settings and reload. The page must be opened as `localhost` or `https`. |
| The **🎤 Speak** button is grey | Your browser has no speech recognition (Firefox). Use Chrome, Edge or Safari, or type. |
| "The recording is too short" | Record for at least one second. |
| The sentence is wrong | The translator is a research model. Sign one clear sentence, facing the camera, with both hands in view. |
| No sound | Check the computer's volume and that **Read the translation aloud** is ticked; press 🔊. |

## Privacy

A recorded or uploaded video is sent to the server, held in a temporary file while it is processed, and deleted
as soon as the sentence is returned. Nothing is stored. Dictation is done by your browser's own speech service.
