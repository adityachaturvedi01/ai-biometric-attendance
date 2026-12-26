# AI Biometric Attendance System 🎓📸

A desktop-based **Computer Vision & Machine Learning Attendance System** developed for the **CBSE Class 12 Artificial Intelligence (Subject Code: 843) Capstone Project**. Built with Python, OpenCV, and Tkinter, this application automates classroom attendance by recognizing students in real-time, syncing records with Excel/CSV rosters, and generating visual attendance analytics.

---

## 🎯 Problem Statement
Traditional roll-call attendance in classrooms is time-consuming, disrupts teaching flow, and is prone to manual errors or proxy attendance. This project leverages **Computer Vision** to build a fast, contactless, and automated attendance register with built-in data visualization.

---

## 🔄 AI Project Cycle Implementation
* **Problem Scoping:** Defined the need for an automated, error-free classroom attendance tool using the 4Ws Problem Canvas.
* **Data Acquisition:** Captures **5 grayscale facial images** per student via webcam during registration (`Student_Images/` folder) and links them to a Master Class Roster (`.xlsx` or `.csv`).
* **Data Exploration & Preprocessing:** Converts frames to grayscale, detects facial regions using **Haar Cascade Classifiers**, crops the region of interest (ROI), and standardizes images to `200x200` pixels for consistent model training.
* **Modelling:** Trains an **LBPH (Local Binary Pattern Histogram)** Face Recognizer on the captured dataset to predict student identities in real-time.
* **Evaluation:** Uses a confidence threshold (`< 75`) to filter out unknown faces and minimize false positives, alongside a built-in diagnostic camera testing tool.

---

## ✨ Key Features
* **Smart Roster Linking (`[0]`):** Imports any `.xlsx` or `.csv` class list and automatically detects Roll Number and Name columns regardless of header variations.
* **Student Registration (`[1]`):** Search students by Name or Roll Number (or add new ones) and capture 5 training face samples with live bounding-box feedback.
* **Real-Time AI Attendance (`[2]`):** Detects and recognizes faces live via webcam, marks them Present (`P`), plays an audio confirmation beep, and prevents duplicate entries.
* **End-of-Day Sync (`[3]`):** Automatically marks unrecognized students as Absent (`A`), syncs records back to the original Master Excel/CSV file, and displays a daily summary.
* **Attendance Analytics (`[4]`):** Generates **Matplotlib bar graphs** showing daily student turnout filtered by Month and Week.
* **In-App Register Viewer (`[5]`):** Displays a color-coded, scrollable attendance table directly inside the GUI.
* **Cross-Platform Camera Diagnostics (`[6]`):** Includes a built-in webcam troubleshooting tool supporting Windows (`DSHOW`/`MSMF`), macOS (`AVFOUNDATION`), and Linux (`V4L2`).

---

## 🛠️ Tech Stack & Libraries Used
* **Language:** Python 3.x
* **Computer Vision & AI:** `opencv-contrib-python` (Haar Cascade & LBPH Face Recognizer)
* **GUI Framework:** `tkinter` & `ttk`
* **Data Handling:** `pandas`, `numpy`, `openpyxl`
* **Data Visualization:** `matplotlib`

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install the required dependencies:**
   *(Note: `opencv-contrib-python` is required for the LBPH face recognizer module)*
   ```bash
   pip install opencv-contrib-python pandas numpy matplotlib openpyxl
   ```

3. **Run the application:**
   ```bash
   python main_attendance_L8YfZM.py
   ```
   *(Rename the file to `main.py` if preferred)*

---

## 📂 Project Structure
```text
├── main_attendance_L8YfZM.py   # Main application script (GUI + AI Engine)
├── Student_Images/             # Auto-generated folder storing 200x200 face datasets
├── Attendance_Register.csv     # Auto-generated live session attendance log
└── README.md                   # Project documentation
```
