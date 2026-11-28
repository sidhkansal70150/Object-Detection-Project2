# 👁️ AI-Based Smart Vision Assistant for Visually Impaired People

An assistive computer vision and artificial intelligence application designed to empower visually impaired individuals by detecting everyday objects in real time using a standard webcam and announcing their identity and spatial position through natural voice synthesis.

---

## 🌟 Key Features

1. **Real-Time YOLO Object Recognition**:
   - Powered by pretrained **Ultralytics YOLOv8 / YOLO11** trained on the COCO dataset (80 common object categories).
   - Detects multiple objects simultaneously (e.g., *person*, *chair*, *bottle*, *laptop*, *cell phone*, *book*, *backpack*, *cup*, *door*, etc.).
   - Computes bounding boxes, class labels, and confidence percentages.

2. **3-Zone Spatial Positioning Logic**:
   - The camera visual field is divided into three equal horizontal sectors:
     - **LEFT (0% – 33%):** Objects positioned to the user's left.
     - **CENTER (33% – 66%):** Objects located straight ahead.
     - **RIGHT (66% – 100%):** Objects positioned to the user's right.
   - Computes horizontal centroids $c_x = \frac{x_1 + x_2}{2}$ to categorize spatial location.
   - Formulates natural spoken directions:
     - *"Person detected on your left."*
     - *"Bottle detected in the center."*
     - *"Chair detected on your right."*

3. **Intelligent Non-Blocking Voice Assistant**:
   - **Asynchronous Queue Worker:** Audio synthesis runs in a separate thread, ensuring video stream frame rates never drop or stutter.
   - **Dual TTS Engine:**
     - **macOS Native `say` Synthesizer:** Zero-latency, crystal-clear speech without external audio driver issues.
     - **`pyttsx3` Cross-Platform Engine:** Seamless fallback for Windows and Linux systems.
   - **Smart Cooldown & De-duplication:** Prevents repetitive audio spamming by tracking individual object-zone cooldowns (default: 4 seconds).
   - **Manual Override:** One-click *"Announce Objects Now"* button for instant scene description.
   - **Speech Controls:** Adjustable speech rate (words per minute), volume, and mute toggles.

4. **Accessible Streamlit Dashboard**:
   - Large readable typography, high-contrast dark palette, and clear visual indicators.
   - Large Start and Stop camera controls.
   - Real-time statistics counters (Total objects, Left count, Center count, Right count).
   - Live activity transcript logging recent spoken alerts with timestamps.

5. **Dual Execution Options**:
   - **Streamlit Web Dashboard (`app_streamlit.py`):** Rich, accessible browser interface with configuration sidebars.
   - **Standalone Desktop OpenCV Application (`app_opencv.py`):** High-FPS native desktop window with real-time HUD overlays and keyboard hotkeys—ideal for live classroom presentations.

---

## 📁 Project Structure

```
ai-vision-voice-assistant/
├── app_streamlit.py       # Streamlit Web Dashboard with accessible UI
├── app_opencv.py          # Standalone high-FPS OpenCV desktop application
├── detector.py            # YOLOv8/11 object detector & 3-zone spatial positioning
├── voice_assistant.py     # Thread-safe TTS engine (say / pyttsx3) with cooldown queue
├── test_system.py         # Hardware & dependency self-diagnostic utility
├── run.sh                 # One-click startup and execution bash script
├── requirements.txt       # Python dependencies
├── .gitignore             # Standard git exclusions
└── README.md              # Project documentation and user guide
```

---

## 🛠️ Installation & Setup (macOS & VS Code)

### Step 1: Open Project in VS Code
1. Open **VS Code**.
2. Press `File` -> `Open Folder...` (or `Cmd + O`).
3. Select the project folder:
   `/Users/sidhkansal/.gemini/antigravity/scratch/ai-vision-voice-assistant`

### Step 2: Open Terminal in VS Code
Open the integrated terminal in VS Code using the shortcut:
`Ctrl + \`` (backtick) or `Terminal` -> `New Terminal`.

### Step 3: Create & Activate Virtual Environment
```bash
# Create virtual environment
python3 -m venv .venv

# Activate virtual environment on macOS
source .venv/bin/activate
```

### Step 4: Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note for macOS Users:** On macOS, text-to-speech works out of the box using Apple's built-in `/usr/bin/say` utility, which provides zero latency and no threading conflicts!

---

## 🧪 System Diagnostics & Health Check

Before running the full application, run the automated diagnostic script to verify your camera, audio synthesizer, and dependencies:

```bash
python test_system.py
```

This verifies:
- [✓] Python version & architecture
- [✓] Dependency installation status
- [✓] Webcam hardware accessibility
- [✓] Voice audio output
- [✓] YOLO model loading

---

## 🚀 Running the Application

### Option A: Accessible Streamlit Web Dashboard (Recommended for UI & Presentation)

Launch the web dashboard:
```bash
streamlit run app_streamlit.py
```
Or simply use the runner script:
```bash
./run.sh
```

- Open your browser at: `http://localhost:8501`
- Click the large **▶ Start Camera** button.
- Position common objects (e.g., a person, water bottle, phone, or chair) in front of the webcam.
- Listen as the voice assistant announces the object name and position (Left, Center, or Right).

---

### Option B: Standalone Desktop OpenCV Mode (Recommended for Viva / High-FPS Demos)

For direct 30-60 FPS live video display in a native desktop window:

```bash
python app_opencv.py
```
Or via the runner script:
```bash
./run.sh --opencv
```

#### Keyboard Shortcuts in Desktop Mode:
| Key | Action |
|:---:|:---|
| **`Q`** or **`ESC`** | Quit application |
| **`V`** | Toggle Voice announcements ON / OFF |
| **`A`** | Manually announce all detected objects now |
| **`SPACE`** | Pause / Resume detection feed |
| **`F`** | Toggle between Assistive-only objects vs all 80 COCO categories |
| **`C`** | Switch camera device index (0, 1, 2) |

---

## 🍎 macOS Camera Permission Troubleshooting

If the camera feed shows a black screen or permission error on macOS:

1. Open **System Settings** on your Mac.
2. Navigate to **Privacy & Security** -> **Camera**.
3. Ensure the toggle is switched **ON** for:
   - **Visual Studio Code**
   - **Terminal** (or iTerm)
   - **Python** (if listed)
4. Restart your terminal or VS Code window.

---

## 🧠 How the 3-Zone Spatial Algorithm Works

```
+-------------------+-------------------+-------------------+
|     LEFT ZONE     |    CENTER ZONE    |    RIGHT ZONE     |
|   (0% to 33.3%)   |  (33.3% to 66.6%) |  (66.6% to 100%)  |
|                   |                   |                   |
|      [Bottle]     |     [Person]      |      [Chair]      |
|         ●         |         ●         |         ●         |
|      (cx, cy)     |      (cx, cy)     |      (cx, cy)     |
+-------------------+-------------------+-------------------+
```

1. **Centroid Calculation:**
   Given the bounding box coordinates $[x_1, y_1, x_2, y_2]$ produced by YOLO:
   $$c_x = \frac{x_1 + x_2}{2}, \quad c_y = \frac{y_1 + y_2}{2}$$

2. **Zone Determination:**
   Given frame width $W$:
   - If $c_x < \frac{W}{3} \implies \text{\textbf{LEFT}}$
   - If $c_x > \frac{2W}{3} \implies \text{\textbf{RIGHT}}$
   - Otherwise $\implies \text{\textbf{CENTER}}$

3. **Proximity Estimation:**
   $$\text{Area Ratio} = \frac{(x_2 - x_1) \times (y_2 - y_1)}{W \times H}$$
   - Area $> 18\%$ or Height $> 60\% \implies \text{\textbf{Close}}$
   - Area $> 5\%$ or Height $> 28\% \implies \text{\textbf{Medium}}$
   - Otherwise $\implies \text{\textbf{Far}}$

4. **Speech Output Generation:**
   $$\text{Sentence} = \text{"A } [object] \text{ detected } [location]\text{."}$$

---

## 🎯 Target Objects (COCO Dataset Subset)

The system detects all 80 COCO categories, with special optimization for common indoor and assistive objects:
- **People & Furniture:** `person`, `chair`, `couch`, `dining table`, `bed`
- **Personal Belongings:** `backpack`, `handbag`, `umbrella`, `suitcase`, `book`
- **Electronics:** `laptop`, `cell phone`, `keyboard`, `mouse`, `tv`
- **Kitchen & Daily Items:** `bottle`, `cup`, `clock`, `scissors`
- **Outdoor & Mobility:** `car`, `bicycle`, `traffic light`, `stop sign`

---

## 🎓 Tips for a Successful Live Classroom Demonstration

1. **Lighting:** Ensure adequate lighting so the webcam captures sharp edges.
2. **Audio Check:** Test audio volume on your laptop prior to presenting (`python test_system.py`).
3. **Demo Sequence:**
   - First, introduce yourself and step into the **center** of the frame (*"Person detected in the center"*).
   - Place a **water bottle** to your **left** (*"Bottle detected on your left"*).
   - Show a **chair or laptop** to your **right** (*"Chair detected on your right"*).
   - Press the **Announce Now** button to showcase immediate real-time synchronization!


## Deploy on Streamlit Community Cloud

1. Upload these project files to a **public GitHub repository**.
2. In Streamlit Community Cloud, choose **Create app** and connect that repository.
3. Set the main file path to `app_streamlit.py`.
4. Deploy. The first deployment may take several minutes while Python packages and YOLO weights are installed/downloaded.

### Cloud camera note
On a hosted website, the server cannot directly access the visitor's laptop webcam through `cv2.VideoCapture`. Use **Mobile / Web Camera (Cloud & Phone)** for browser camera snapshots, or **Photo File Inspector** to upload an image. The continuous OpenCV webcam mode is intended for local desktop execution.
