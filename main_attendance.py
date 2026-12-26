

import cv2          # OpenCV - the "eyes" of our program.
                    # It controls the webcam and does face detection.

import os           # os lets us talk to the computer's file system
                    # (create folders, check if files exist, etc.)

import pandas as pd # Pandas reads and writes Excel/CSV files.
                    # Think of it as "Python's Excel handler".

from datetime import datetime   # Gives us today's date and time.

import numpy as np  # NumPy handles lists of numbers (arrays).
                    # The AI trainer needs data in this format.

import tkinter as tk                            # Tkinter builds the
from tkinter import ttk, messagebox, simpledialog, filedialog  # visual
                                                # window, buttons,
                                                # and pop-up boxes.

import matplotlib.pyplot as plt  # Matplotlib draws bar graphs and charts.

import platform     # Tells us if the user is on Mac, Windows, or Linux,
                    # so we can make OS-specific adjustments.

import traceback    # Helps us capture full error details when
                    # something goes wrong, for debugging.


# ==========================================
# PART 1: GLOBAL SETTINGS & HELPER TOOLS
# ==========================================

# The name of the folder where all student face photos will be saved.
# We do NOT create this folder when the app starts - we only create it
# the moment we are about to save the very first real photo.
# This keeps the project folder clean during setup and testing.
STUDENT_PHOTOS_FOLDER = "Student_Images"

# These four variables are "empty" at the start.
# They get filled in as the teacher uses the app.
MASTER_EXCEL_FILE  = None   # Will hold the path to the teacher's Excel roster file.
ATTENDANCE_FILE    = None   # Will hold the path to our live CSV attendance register.
main_window        = None   # Will hold the main app window object.
status_label       = None   # Will hold the "Ready / Working..." label at the top.

# A list of all the main menu buttons.
# We keep them here so we can disable ALL of them at once when the
# camera is busy, preventing the teacher from accidentally clicking
# two things at the same time and causing a crash.
all_menu_buttons = []


# ----------------------------------------------------------
# HELPER FUNCTION 1: Get a unique filename for the CSV file
# ----------------------------------------------------------
# If "Attendance_Register.csv" already exists from a previous session,
# this function creates "Attendance_Register_1.csv" instead, then
# "_2.csv", etc. - so old data is never accidentally overwritten.
def get_unique_csv_filename(base_name="Attendance_Register"):
    # Check if the plain name is free to use
    if not os.path.exists(f"{base_name}.csv"):
        return f"{base_name}.csv"
    # If not, keep adding a number until we find a free name
    counter = 1
    while os.path.exists(f"{base_name}_{counter}.csv"):
        counter += 1
    return f"{base_name}_{counter}.csv"


# ----------------------------------------------------------
# HELPER FUNCTION 2: Load attendance data from the CSV file
# ----------------------------------------------------------
# Every time we need to read the register (to check a roll number,
# mark someone present, etc.), we call this function.
# It reads the CSV and gives us back a table (called a DataFrame).
def load_attendance_data():
    if ATTENDANCE_FILE is None:
        return None  # No file loaded yet - return nothing
    return pd.read_csv(ATTENDANCE_FILE)


# ----------------------------------------------------------
# HELPER FUNCTION 3: Save attendance data back to the CSV file
# ----------------------------------------------------------
# After making any change (marking someone Present, adding a new
# student), we immediately call this to write the updated table
# back to the CSV file so nothing is ever lost.
def save_attendance_data(attendance_table):
    if ATTENDANCE_FILE is not None:
        attendance_table.to_csv(ATTENDANCE_FILE, index=False)


# ----------------------------------------------------------
# HELPER FUNCTION 4: Check if the teacher has loaded the roster
# ----------------------------------------------------------
# Many buttons (Register, Mark Attendance, etc.) only make sense
# AFTER the Excel roster has been loaded. This function checks
# that first, and shows a reminder if it hasn't been done yet.
def check_if_roster_is_loaded():
    if ATTENDANCE_FILE is None or MASTER_EXCEL_FILE is None:
        messagebox.showerror(
            "Error",
            "Please load the Class Roster Excel sheet first using Button [0]!"
        )
        return False  # Tell the caller: not ready yet
    return True       # Tell the caller: yes, we're good to go


# ----------------------------------------------------------
# HELPER FUNCTION 5: Clean up roll numbers to a standard format
# ----------------------------------------------------------
# Excel sometimes saves the number 5 as "5.0" (with a decimal).
# If the teacher types "5" but the file has "5.0", the search
# would fail even though it's the same student.
# This function converts ANY format (5, 5.0, "5", "5.0") into
# one clean, consistent string: "5".
def clean_roll_number(roll_number_value):
    try:
        # First convert to float (handles "5.0"), then to int (removes
        # the ".0"), then to string (so we can compare as text).
        as_float   = float(roll_number_value)
        as_integer = int(as_float)
        return str(as_integer)
    except (ValueError, TypeError):
        # If it's already a plain text like "A01", just strip spaces
        return str(roll_number_value).strip()


# ----------------------------------------------------------
# HELPER FUNCTION 6: Load the Face Detection AI Model
# ----------------------------------------------------------
# cv2.CascadeClassifier is a pre-trained AI model that knows
# what a human face looks like. It was trained by OpenCV's
# engineers using thousands of face photos.
# We load it from an XML file that contains all its "knowledge".
#
# Problem on some Mac installs: the XML file path exists but
# the file itself is empty or broken, causing a confusing crash
# ("!empty() Assertion failed") later. So we try THREE possible
# locations for the file and use whichever one actually works.
def load_face_detector_model():
    import sys
    # List of three possible locations where the XML file might live
    possible_xml_paths = [
        # Location 1: The standard path that OpenCV usually provides
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml',

        # Location 2: Next to the cv2 module itself (common on Mac)
        os.path.join(os.path.dirname(cv2.__file__), 'data',
                     'haarcascade_frontalface_default.xml'),

        # Location 3: In the system's shared data folder
        os.path.join(sys.prefix, 'share', 'opencv4',
                     'haarcascades', 'haarcascade_frontalface_default.xml'),
    ]

    for xml_path in possible_xml_paths:
        if os.path.exists(xml_path):
            # Try loading the model from this path
            face_detector = cv2.CascadeClassifier(xml_path)
            # .empty() returns True if loading FAILED (file was broken)
            # We only return it if loading SUCCEEDED (not empty)
            if not face_detector.empty():
                return face_detector

    # If all three paths failed, return an empty (unusable) detector.
    # The calling code checks .empty() and shows a clear error message
    # instead of letting the program crash silently.
    return cv2.CascadeClassifier()

# Load the face detector once when the program starts.
# All functions that need to detect faces will use this same object.
face_detector = load_face_detector_model()


# ----------------------------------------------------------
# CAMERA ERROR MESSAGE (used in multiple places)
# ----------------------------------------------------------
# This message is shown whenever the webcam cannot be opened.
# It covers both Mac and Windows users with step-by-step help.
CAMERA_ERROR_MESSAGE = (
    "Camera not accessible!\n\n"
    "━━━ MAC USERS (most common fix) ━━━\n"
    "Python is NOT in your Camera list yet - that is normal on first run.\n"
    "To force Mac to add it:\n"
    "  1. Open Terminal (Spotlight -> type Terminal -> Enter)\n"
    "  2. Paste and run this one command:\n"
    "     python3 -c \"import cv2; c=cv2.VideoCapture(0,cv2.CAP_AVFOUNDATION); c.release()\"\n"
    "  3. A permission popup should appear - click ALLOW\n"
    "  4. Go to System Settings -> Privacy & Security -> Camera\n"
    "     Python3 / Terminal will now appear - toggle it ON\n"
    "  5. Restart this program\n\n"
    "━━━ WINDOWS USERS ━━━\n"
    "Settings -> Privacy & Security -> Camera\n"
    "Turn ON: 'Camera access' AND 'Let desktop apps access your camera'\n\n"
    "Also close Zoom, Teams, FaceTime, or any other app using the camera."
)


# ----------------------------------------------------------
# HELPER FUNCTION 7: Open the Webcam (cross-platform)
# ----------------------------------------------------------
# cv2.VideoCapture() opens the webcam. But the DEFAULT way of
# calling it is unreliable - it can freeze or fail silently on
# Mac and Windows. The fix is to tell OpenCV WHICH camera "backend"
# (driver system) to use for each operating system.
# We also try two camera indexes (0 = built-in, 1 = external USB)
# so both laptop webcams and plug-in USB cameras work.
def open_webcam():
    current_os = platform.system()

    # Choose which backends (camera driver systems) to try,
    # based on which operating system we are running on.
    if current_os == "Darwin":    # Darwin = macOS
        # CAP_AVFOUNDATION is Apple's native camera framework.
        # This line tells OpenCV: "use Apple's own camera system,
        # not your generic default" - this prevents Mac freezes.
        backends_to_try = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]

    elif current_os == "Windows":
        # DSHOW = DirectShow, MSMF = Media Foundation.
        # Different Windows laptops work with different backends,
        # so we try both to cover all cases.
        backends_to_try = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]

    else:  # Linux or any other OS
        # V4L2 = Video4Linux2, the standard Linux camera framework.
        backends_to_try = [cv2.CAP_V4L2, cv2.CAP_ANY]

    # Try each backend with each camera index
    for backend in backends_to_try:
        for camera_index in (0, 1):
            try:
                webcam = cv2.VideoCapture(camera_index, backend)
            except Exception:
                # Some backend+index combinations throw an error instead
                # of just failing. We catch it and try the next option.
                continue
            if webcam is not None and webcam.isOpened():
                return webcam   # Found a working camera - return it!
            if webcam is not None:
                webcam.release()  # This one didn't work, release it

    # Nothing worked. Return a closed VideoCapture so the calling
    # code's normal ".isOpened()" check can detect the failure
    # cleanly, instead of crashing with a None error.
    return cv2.VideoCapture()


# ----------------------------------------------------------
# HELPER FUNCTION 8: Play a beep sound when attendance is marked
# ----------------------------------------------------------
# A short beep plays every time a student is successfully recognized,
# giving audio confirmation that their attendance was marked.
# Mac, Windows, and Linux each need a different method for this.
def play_beep_sound():
    current_os = platform.system()
    try:
        if current_os == "Darwin":      # Mac: use built-in sound player
            os.system("afplay /System/Library/Sounds/Glass.aiff &")
        elif current_os == "Windows":   # Windows: use winsound module
            import winsound
            winsound.Beep(1000, 200)    # 1000 Hz tone for 200 milliseconds
        else:                           # Linux: use terminal bell character
            print('\a')
    except Exception:
        pass  # If beep fails for any reason, silently ignore it


# ----------------------------------------------------------
# HELPER FUNCTION 9: Update the status bar text
# ----------------------------------------------------------
# The status label at the top of the screen shows "Ready" normally
# but changes to "Opening camera..." or "Working..." during tasks.
# This gives the teacher visual feedback that the app is active.
def update_status_label(new_text, text_color="black"):
    if status_label is not None:
        status_label.config(text=new_text, fg=text_color)
        # update_idletasks() forces the window to redraw immediately
        # so the new status text appears right away, not after the
        # long task finishes.
        if main_window:
            main_window.update_idletasks()


# ----------------------------------------------------------
# HELPER FUNCTION 10: Enable or disable all menu buttons
# ----------------------------------------------------------
# When the camera is running, we disable (grey out) all buttons
# so the teacher cannot accidentally start two tasks at once.
# When the camera task finishes (even if it crashes), we always
# re-enable the buttons using a "finally" block - so they can
# NEVER get permanently stuck in the disabled/grey state.
def set_all_buttons_busy(camera_is_busy):
    # If busy=True, set state to "disabled" (greyed out).
    # If busy=False, set state to "normal" (clickable again).
    new_button_state = "disabled" if camera_is_busy else "normal"
    for button in all_menu_buttons:
        button.config(state=new_button_state)
    if main_window:
        main_window.update_idletasks()


# ----------------------------------------------------------
# HELPER FUNCTION 11: Global error catcher for all buttons
# ----------------------------------------------------------
# By default, if a button's function crashes with an error,
# Tkinter silently swallows the error - the button just appears
# to do nothing. This is very confusing for the user.
# This function replaces Tkinter's default error handler so that
# ANY error anywhere in the app shows up as a readable popup,
# and ALWAYS re-enables the buttons even after a crash.
def handle_unexpected_error(error_type, error_value, error_traceback):
    # Format the full error details into a readable text block
    full_error_text = "".join(
        traceback.format_exception(error_type, error_value, error_traceback)
    )
    # Print to console for developers to read
    print(full_error_text)
    # Always re-enable buttons and reset status after any error
    set_all_buttons_busy(False)
    update_status_label("Ready", "black")
    # Show a readable popup to the user
    messagebox.showerror(
        "Unexpected Error",
        f"Something went wrong:\n\n{error_value}\n\n"
        "Full technical details were printed to the console."
    )


# ==========================================
# [0] LOAD MASTER EXCEL ROSTER
# ==========================================
# This is the very first thing the teacher does when starting the app.
# The teacher selects their class Excel file (e.g., ClassX_roster.xlsx).
# We read it, identify the "Roll Number" and "Name" columns (even if
# they have different heading names like "S.No." or "Student Name"),
# and save a copy as our live CSV attendance register.
def browse_and_load_roster_file():
    # These two variables are declared "global" because we need to
    # update them here and have the changes visible to ALL other functions.
    global MASTER_EXCEL_FILE, ATTENDANCE_FILE

    # Show a friendly instruction before opening the file browser
    messagebox.showinfo(
        "Instructions",
        "NOTE: Please select an Excel or CSV file that contains the class roster.\n\n"
        "Your file should ideally have these two columns:\n"
        "1) Roll Number (or Serial Number)\n"
        "2) Name of Student"
    )

    # Open the OS file picker dialog so the teacher can browse to their file
    chosen_file_path = filedialog.askopenfilename(
        title="Select Class Roster (Excel/CSV)",
        filetypes=[("Excel Files", "*.xlsx"), ("CSV Files", "*.csv")]
    )

    # If the teacher cancelled without choosing a file, do nothing
    if not chosen_file_path:
        return

    # Save the chosen path into our global variable
    MASTER_EXCEL_FILE = chosen_file_path

    try:
        # Read the file into a table (DataFrame) using Pandas.
        # Pandas can read both .xlsx and .csv formats.
        if MASTER_EXCEL_FILE.endswith(".csv"):
            excel_data = pd.read_csv(MASTER_EXCEL_FILE)
        else:
            excel_data = pd.read_excel(MASTER_EXCEL_FILE)

        # Clean up column names: remove accidental spaces at the edges
        # (e.g., " Name " becomes "Name")
        excel_data.columns = [str(col).strip() for col in excel_data.columns]

        # SMART COLUMN DETECTION:
        # Teachers give their columns many different names.
        # We have a list of all common variations for the Roll Number column
        # and the Name column, so we can recognize them all.
        roll_number_column_aliases = [
            "s.no.", "s.no", "s no", "serial no", "serial number",
            "s. no.", "s. no", "roll no", "rollno", "roll number",
            "roll_no", "roll", "id", "student id", "admission no",
            "admission number"
        ]
        student_name_column_aliases = [
            "name", "student name", "student_name", "name of student",
            "names", "full name", "student"
        ]

        # Go through each column in the file and rename it to our
        # standard names ("Roll_No" and "Student_Name") if we recognize it.
        for column_name in excel_data.columns:
            column_name_lowercase = column_name.lower()
            if column_name_lowercase in roll_number_column_aliases:
                excel_data.rename(columns={column_name: "Roll_No"}, inplace=True)
            elif column_name_lowercase in student_name_column_aliases:
                excel_data.rename(columns={column_name: "Student_Name"}, inplace=True)

        # POSITIONAL FALLBACK:
        # If the column names still weren't recognized BUT the file has
        # exactly 2 columns, we safely assume: Column 1 = Roll No, Column 2 = Name.
        # This handles unusual regional language headers like "Kram Sankhya".
        columns_not_detected = (
            "Roll_No" not in excel_data.columns or
            "Student_Name" not in excel_data.columns
        )
        if columns_not_detected and len(excel_data.columns) == 2:
            excel_data.columns = ["Roll_No", "Student_Name"]

        # If we STILL couldn't find the right columns, show an error
        if "Roll_No" not in excel_data.columns or "Student_Name" not in excel_data.columns:
            messagebox.showerror(
                "Error",
                "We could not find 'Roll_No' or 'Student_Name' columns, "
                "and the sheet has more than 2 columns so we can't guess.\n\n"
                "Please rename your columns to 'Roll_No' and 'Student_Name' "
                "(or 'Roll No' / 'Name') and load the file again."
            )
            MASTER_EXCEL_FILE = None
            return

        # Clean all roll numbers to a consistent format right away
        # (converts "5.0" to "5", etc.) so searches always work correctly.
        excel_data["Roll_No"] = excel_data["Roll_No"].apply(clean_roll_number)

    except Exception as file_read_error:
        messagebox.showerror("Error", f"Could not read the file!\n{file_read_error}")
        MASTER_EXCEL_FILE = None
        return

    # Create a unique filename for our live CSV session file
    ATTENDANCE_FILE = get_unique_csv_filename()

    # Save the roster data into our new CSV file
    save_attendance_data(excel_data)

    messagebox.showinfo(
        "Success",
        f"Master Database Linked!\n\n"
        f"Original: {os.path.basename(MASTER_EXCEL_FILE)}\n"
        f"Live Session CSV: {ATTENDANCE_FILE}"
    )


# ==========================================
# PART 2: REGISTER NEW STUDENT (Face Photo Capture)
# ==========================================
# This function is run ONCE per student (before the first attendance session).
# The teacher enters a student's roll number, then the student sits in front
# of the webcam. We take 5 photos of their face and save them to disk.
# Later, the AI will use these saved photos to recognize the student.
def register_student():
    # First, make sure the roster has been loaded
    if not check_if_roster_is_loaded():
        return

    # Load the current attendance table from the CSV
    attendance_table = load_attendance_data()
    attendance_table['Roll_No'] = attendance_table['Roll_No'].astype(str)

    # -------------------------------------------------------
    # STEP 1: Show a custom popup asking HOW to search -
    # by Roll Number OR by Name. This makes it easy to find
    # a student even if you don't remember their roll number.
    # -------------------------------------------------------

    # We build a small Tkinter popup window for this choice.
    search_choice_window = tk.Toplevel()
    search_choice_window.title("Register / Find Student")
    search_choice_window.geometry("400x200")
    search_choice_window.configure(bg="#ADD8E6")
    search_choice_window.grab_set()   # Lock focus to this window

    tk.Label(
        search_choice_window,
        text="How do you want to find the student?",
        font=("Helvetica", 12, "bold"), bg="#ADD8E6", fg="black"
    ).pack(pady=15)

    tk.Label(
        search_choice_window,
        text="Type a Roll Number OR a Name below:",
        font=("Helvetica", 10), bg="#ADD8E6", fg="black"
    ).pack()

    # Text entry box where teacher types roll number or name
    search_input_box = tk.Entry(search_choice_window, font=("Helvetica", 13), width=25, justify="center")
    search_input_box.pack(pady=10)
    search_input_box.focus()   # Auto-focus the box so teacher can type immediately

    # This variable will hold the teacher's final typed value
    search_value = {"text": None}

    def on_ok_clicked():
        search_value["text"] = search_input_box.get().strip()
        search_choice_window.destroy()

    def on_cancel_clicked():
        search_choice_window.destroy()

    # Pressing Enter key also confirms, same as clicking OK
    search_input_box.bind("<Return>", lambda e: on_ok_clicked())

    button_row = tk.Frame(search_choice_window, bg="#ADD8E6")
    button_row.pack(pady=5)
    tk.Button(button_row, text="OK",     font=("Helvetica", 11, "bold"),
              command=on_ok_clicked,     width=10, bg="#4A7FBF", fg="white").pack(side="left",  padx=10)
    tk.Button(button_row, text="Cancel", font=("Helvetica", 11, "bold"),
              command=on_cancel_clicked, width=10).pack(side="right", padx=10)

    # Wait for teacher to close the popup before continuing
    search_choice_window.wait_window()

    # If teacher cancelled or typed nothing, stop here
    typed_input = search_value["text"]
    if not typed_input:
        return

    # -------------------------------------------------------
    # STEP 2: Decide if teacher typed a Roll Number or a Name.
    # If the input is all digits -> treat as Roll Number.
    # If it contains letters   -> treat as Name search.
    # -------------------------------------------------------
    search_result = pd.DataFrame()   # Start with an empty result
    clean_roll    = None
    student_name  = ""
    is_this_a_new_student = False

    if typed_input.isdigit():
        # --- SEARCH BY ROLL NUMBER ---
        clean_roll   = str(int(typed_input))
        search_result = attendance_table[attendance_table['Roll_No'] == clean_roll]
    else:
        # --- SEARCH BY NAME ---
        # Case-insensitive search: "ayush" matches "Ayush Chaturvedi"
        name_matches = attendance_table[
            attendance_table['Student_Name'].str.lower().str.contains(
                typed_input.lower(), na=False
            )
        ]
        if not name_matches.empty:
            if len(name_matches) > 1:
                # Multiple students matched - show all matches and ask
                # teacher to confirm which one they want
                names_list = "\n".join(
                    f"Roll {row['Roll_No']}: {row['Student_Name']}"
                    for _, row in name_matches.iterrows()
                )
                chosen_roll = simpledialog.askstring(
                    "Multiple Found",
                    f"Multiple students match '{typed_input}':\n\n{names_list}\n\n"
                    "Please type the exact Roll Number of the student you want:"
                )
                if not chosen_roll:
                    return
                clean_roll    = str(int(chosen_roll))
                search_result = attendance_table[attendance_table['Roll_No'] == clean_roll]
            else:
                # Exactly one match found - use it directly
                search_result = name_matches
                clean_roll    = search_result.iloc[0]['Roll_No']
        # If no name match found, search_result stays empty (new student)

    if not search_result.empty:
        # CASE A: Student found in the roster
        student_name = search_result.iloc[0]['Student_Name']
        if clean_roll is None:
            clean_roll = search_result.iloc[0]['Roll_No']
        teacher_confirmed = messagebox.askyesno(
            "Student Found",
            f"Found: Roll {clean_roll} — {student_name}\n\n"
            "Do you want to capture their face photo now?"
        )
        if not teacher_confirmed:
            messagebox.showinfo("Cancelled", "No photo was captured. Nothing was changed.")
            return
    else:
        # CASE B: Not found in roster - this is a brand new student
        # If they searched by name (not a digit), use that as the name
        if not typed_input.isdigit():
            # Teacher typed a name that doesn't exist yet
            student_name = typed_input
            new_roll = simpledialog.askstring(
                "New Student",
                f"Name '{typed_input}' not found in roster.\n\n"
                "Please enter their Roll Number:"
            )
            if not new_roll or not new_roll.strip().isdigit():
                messagebox.showinfo("Cancelled", "Registration cancelled.")
                return
            clean_roll = str(int(new_roll.strip()))
        else:
            # Teacher typed a roll number that doesn't exist yet
            student_name = simpledialog.askstring(
                "New Student",
                f"Roll Number {clean_roll} is NEW!\n\n"
                "Please enter the Name of the Student:"
            )
            if not student_name:
                messagebox.showinfo("Cancelled", "Registration cancelled - no name was entered.")
                return
        is_this_a_new_student = True
        # IMPORTANT: We do NOT add this student to the CSV yet.
        # We only add them AFTER at least one photo is successfully saved.
        # This prevents "ghost" entries for students whose camera
        # capture was cancelled or failed.

    # Tell the user the camera is about to open
    update_status_label(f"Opening camera for {student_name}...", "blue")
    # Grey out all buttons so no other action can be triggered
    set_all_buttons_busy(True)

    # Open the webcam using our cross-platform helper function
    webcam = open_webcam()
    number_of_photos_captured = 0

    try:
        # Check if the camera opened successfully
        if not webcam.isOpened():
            messagebox.showerror("Camera Error", CAMERA_ERROR_MESSAGE)
            return

        # Check if the face detection AI model loaded correctly.
        # .empty() returns True if the model failed to load.
        if face_detector.empty():
            messagebox.showerror(
                "Setup Error",
                "The face detection model could not be loaded.\n\n"
                "Please run this in Terminal to fix it:\n\n"
                "pip install --force-reinstall opencv-contrib-python"
            )
            return

        # We take 5 photos (not just 1) because more training examples
        # = better recognition accuracy during live attendance.
        TOTAL_PHOTOS_NEEDED = 5
        camera_window_title = "Registration - Press SPACE or ENTER to capture"
        has_camera_window_been_shown = False

        # On macOS, OpenCV windows open BEHIND other windows by default.
        # This makes it look like nothing happened even though the camera
        # IS running (the green light is on but the window is hidden).
        # namedWindow + WND_PROP_TOPMOST forces the window to the front.
        cv2.namedWindow(camera_window_title, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(camera_window_title, cv2.WND_PROP_TOPMOST, 1)

        # Show instructions to the teacher before starting the capture loop
        messagebox.showinfo(
            "Instruction",
            f"We will capture {TOTAL_PHOTOS_NEEDED} photos of the student's face.\n\n"
            "Press 'SPACE' or 'ENTER' each time to capture a photo.\n"
            "Slightly turn your head between photos for better accuracy.\n"
            "Press 'ESC' to cancel."
        )

        # === MAIN PHOTO CAPTURE LOOP ===
        # This loop runs continuously, reading one frame from the
        # webcam at a time and displaying it on screen.
        # It stops when we have captured all 5 photos.
        while number_of_photos_captured < TOTAL_PHOTOS_NEEDED:

            # This line keeps the Tkinter window responsive during the
            # OpenCV camera loop. Without it, the main window freezes
            # (turns black) on Mac while the camera is open.
            if main_window:
                main_window.update()

            # If the teacher closed the camera window using the [X] button,
            # stop the loop gracefully instead of freezing.
            if has_camera_window_been_shown:
                window_is_still_open = cv2.getWindowProperty(
                    camera_window_title, cv2.WND_PROP_VISIBLE
                )
                if window_is_still_open < 1:
                    break

            # Read ONE frame (one image) from the webcam
            # "read_success" is True if the frame was captured successfully
            read_success, color_frame = webcam.read()
            if not read_success:
                messagebox.showerror("Camera Error", "Failed to read from webcam. It might be blocked.")
                break

            # Convert the color frame to grayscale.
            # The face detection algorithm works on grayscale images
            # because it only needs brightness info, not color.
            # This is also faster to process.
            gray_frame = cv2.cvtColor(color_frame, cv2.COLOR_BGR2GRAY)

            # === FACE DETECTION ===
            # detectMultiScale scans the grayscale image at multiple zoom
            # levels ("scales") to find face-shaped patterns.
            # It returns a list of rectangles, each one surrounding a face.
            # scaleFactor=1.2 means "zoom out by 20% at each scale level"
            # minNeighbors=5  means "a face must be confirmed 5 times to count"
            # minSize=(100,100) means "ignore faces smaller than 100x100 pixels"
            detected_faces = face_detector.detectMultiScale(
                gray_frame,
                scaleFactor=1.2,
                minNeighbors=5,
                minSize=(100, 100)
            )

            # Draw a yellow box around each detected face so the student
            # can see exactly what the camera is focusing on.
            display_frame = color_frame.copy()
            for (face_x, face_y, face_w, face_h) in detected_faces:
                cv2.rectangle(
                    display_frame,
                    (face_x, face_y),
                    (face_x + face_w, face_y + face_h),
                    (0, 255, 255), 2   # Yellow color, 2px thick border
                )
                cv2.putText(
                    display_frame, "Face Detected",
                    (face_x, face_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
                )

            # Show a progress counter at the top of the camera window
            progress_text = (
                f"Photo {number_of_photos_captured + 1} of "
                f"{TOTAL_PHOTOS_NEEDED} - Press SPACE"
            )
            cv2.putText(
                display_frame, progress_text,
                (10, 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 0, 0), 2
            )

            # Display the frame (with the yellow box drawn on it) on screen
            cv2.imshow(camera_window_title, display_frame)
            has_camera_window_been_shown = True

            # waitKey(1) waits 1 millisecond for a key press.
            # It also processes window events (so the window doesn't freeze).
            # The result is the ASCII code of the key that was pressed.
            key_pressed = cv2.waitKey(1)

            if key_pressed % 256 == 32 or key_pressed % 256 == 13:
                # SPACE (ASCII 32) or ENTER (ASCII 13) was pressed
                # - teacher wants to capture this photo

                if len(detected_faces) == 0:
                    # No face is visible right now - warn and wait
                    messagebox.showwarning(
                        "Warning",
                        "No face detected! Please look directly at "
                        "the camera and try again."
                    )
                    continue

                # Extract the first detected face from the frame
                face_x, face_y, face_w, face_h = detected_faces[0]
                # Crop just the face area out of the grayscale frame
                cropped_face = gray_frame[face_y:face_y+face_h, face_x:face_x+face_w]
                # Resize it to a standard 200x200 pixels.
                # All saved photos must be the same size so the AI
                # can compare them fairly during recognition.
                resized_face = cv2.resize(cropped_face, (200, 200))

                number_of_photos_captured += 1

                # Build the filename: "5_Ayush Chaturvedi_1.jpg"
                # Format: RollNumber_StudentName_PhotoNumber.jpg
                photo_filename = (
                    f"{clean_roll}_{student_name}_{number_of_photos_captured}.jpg"
                )

                # Create the Student_Images folder now (if it doesn't exist yet)
                if not os.path.exists(STUDENT_PHOTOS_FOLDER):
                    os.makedirs(STUDENT_PHOTOS_FOLDER)

                # Save the face image to disk
                full_save_path = os.path.join(STUDENT_PHOTOS_FOLDER, photo_filename)
                cv2.imwrite(full_save_path, resized_face)

            elif key_pressed % 256 == 27:
                # ESC key (ASCII 27) was pressed - cancel the capture
                break

    finally:
        # This "finally" block ALWAYS runs, even if something above crashed.
        # Without this, a mid-loop error would leave the camera locked open.
        # The next time the teacher tried to open the camera, it would fail
        # with "Camera not found" until the entire program was restarted.
        webcam.release()           # Release the camera hardware
        cv2.destroyAllWindows()    # Close the OpenCV camera window
        set_all_buttons_busy(False)  # Re-enable all the menu buttons
        update_status_label("Ready", "black")  # Reset the status text

    # === AFTER THE LOOP: Save student to roster if needed ===
    if number_of_photos_captured > 0:
        if is_this_a_new_student:
            # NOW (only after photos are safely on disk) we add the
            # new student to the attendance CSV.
            new_student_row = {
                "Roll_No": clean_roll,
                "Student_Name": student_name
            }
            attendance_table = pd.concat(
                [attendance_table, pd.DataFrame([new_student_row])],
                ignore_index=True
            )
            save_attendance_data(attendance_table)

        messagebox.showinfo(
            "Success",
            f"{number_of_photos_captured} photo(s) saved for {student_name}!\n\n"
            "Student has been added to the roster."
        )
    else:
        # No photos were taken (teacher pressed ESC or camera failed)
        if is_this_a_new_student:
            messagebox.showwarning(
                "Cancelled",
                f"No photos were captured for {student_name}.\n\n"
                f"They have NOT been added to the roster. "
                f"Please run Registration again for Roll Number {clean_roll}."
            )
        else:
            messagebox.showwarning(
                "Cancelled", "No photos were captured. Registration was not completed."
            )


# ==========================================
# PART 3: MARK LIVE ATTENDANCE (AI Face Recognition)
# ==========================================
# This is the main AI feature of the project.
# Step 1: We load all the saved face photos from "Student_Images" folder.
# Step 2: We "train" the AI recognizer on these photos.
# Step 3: We open the webcam in a live loop.
# Step 4: For every face the camera sees, the AI compares it against all
#         the saved photos and predicts which student it is.
# Step 5: If the confidence is high enough, we mark that student as
#         Present (P) in the attendance register and play a beep.
def mark_live_attendance():
    if not check_if_roster_is_loaded():
        return

    # Lists to hold training data for the AI
    all_face_images  = []   # Will contain the grayscale face photo arrays
    all_roll_numbers = []   # Will contain the matching roll number for each photo

    # Check if the Student_Images folder exists at all.
    # If it doesn't, no one has been registered yet.
    if os.path.exists(STUDENT_PHOTOS_FOLDER):
        saved_photo_files = os.listdir(STUDENT_PHOTOS_FOLDER)
    else:
        saved_photo_files = []

    # === LOAD ALL SAVED FACE PHOTOS ===
    for photo_filename in saved_photo_files:
        # Only process image files
        if not (photo_filename.endswith(".jpg") or photo_filename.endswith(".png")):
            continue
        try:
            # The filename format is "RollNo_Name_PhotoNum.jpg"
            # Split by "_" and take the first part to get the roll number
            roll_number_from_filename = int(photo_filename.split("_")[0])

            # Build the full path to this photo file
            full_photo_path = os.path.join(STUDENT_PHOTOS_FOLDER, photo_filename)

            # Load the photo as a grayscale image
            # IMREAD_GRAYSCALE tells OpenCV to load it in black-and-white
            loaded_face_image = cv2.imread(full_photo_path, cv2.IMREAD_GRAYSCALE)

            # Skip this file if it couldn't be read (corrupted file, etc.)
            if loaded_face_image is None:
                continue

            # If the saved image is not already 200x200, try to detect
            # the face in it and crop/resize it to the standard size.
            if loaded_face_image.shape != (200, 200):
                faces_in_saved_photo = face_detector.detectMultiScale(
                    loaded_face_image, scaleFactor=1.2, minNeighbors=5
                )
                if len(faces_in_saved_photo) > 0:
                    fx, fy, fw, fh = faces_in_saved_photo[0]
                    loaded_face_image = loaded_face_image[fy:fy+fh, fx:fx+fw]
                    loaded_face_image = cv2.resize(loaded_face_image, (200, 200))
                else:
                    continue  # Can't find a face in this saved photo, skip it

            # Add this photo and its label to our training lists
            all_face_images.append(loaded_face_image)
            all_roll_numbers.append(roll_number_from_filename)

        except Exception as photo_load_error:
            print(f"Could not load image {photo_filename}. Error: {photo_load_error}")

    # If we didn't find any valid face photos, we can't do recognition
    if not all_face_images:
        messagebox.showwarning(
            "Missing Photos",
            "No student photos found in the 'Student_Images' folder!\n\n"
            "The AI needs face photos to mark attendance. Just having "
            "their name in the Excel sheet is not enough.\n\n"
            "Please use '[1] Register New Student' to capture photos first."
        )
        return

    # === TRAIN THE AI RECOGNIZER ===
    messagebox.showinfo("Training", "Training AI model on saved photos. Please wait...")

    try:
        # LBPHFaceRecognizer = Local Binary Pattern Histogram Face Recognizer.
        # This is a classic, fast AI algorithm that learns what each person's
        # face looks like by studying patterns of light and dark pixels.
        # It's part of the "contrib" (extra features) package of OpenCV.
        ai_face_recognizer = cv2.face.LBPHFaceRecognizer_create()
    except AttributeError:
        # If cv2.face doesn't exist, the user has the basic "opencv-python"
        # package instead of "opencv-contrib-python". The contrib version
        # is required for face recognition features.
        messagebox.showerror(
            "Missing Package",
            "Face recognition needs the 'opencv-contrib-python' package.\n\n"
            "Please close this app, then in your terminal run:\n\n"
            "pip uninstall opencv-python\n"
            "pip install opencv-contrib-python\n\n"
            "Then restart the program."
        )
        return

    # .train() feeds ALL the face photos and their labels (roll numbers)
    # to the AI. After this, the AI "knows" what each student looks like.
    # np.array() converts our Python list of roll numbers into a NumPy
    # array, which is the format the AI trainer requires.
    ai_face_recognizer.train(all_face_images, np.array(all_roll_numbers))

    # Load the attendance table and prepare today's date column
    attendance_table = load_attendance_data()
    attendance_table['Roll_No'] = attendance_table['Roll_No'].astype(str)
    todays_date_column = datetime.now().strftime("%d-%b-%Y")  # e.g. "16-Aug-2026"

    # Add today's date as a new column if it doesn't already exist
    if todays_date_column not in attendance_table.columns:
        attendance_table[todays_date_column] = ""

    # Open the webcam
    update_status_label("Opening camera for live attendance...", "blue")
    set_all_buttons_busy(True)
    webcam = open_webcam()

    try:
        if not webcam.isOpened():
            messagebox.showerror("Camera Error", CAMERA_ERROR_MESSAGE)
            return

        messagebox.showinfo(
            "Instruction",
            "Starting Live Attendance.\n"
            "Please come one at a time.\n"
            "Press 'q' to stop."
        )

        live_window_title = "Live Attendance System"
        has_live_window_been_shown = False

        # Same Mac fix as in Registration: force the window to the front
        cv2.namedWindow(live_window_title, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(live_window_title, cv2.WND_PROP_TOPMOST, 1)

        # === LIVE RECOGNITION LOOP ===
        # This runs continuously, frame by frame, until the teacher
        # presses 'q' or closes the window.
        while True:

            # Keep the Tkinter window responsive (prevents Mac freeze)
            if main_window:
                main_window.update()

            # Stop if teacher closed the window with the [X] button
            if has_live_window_been_shown:
                window_still_open = cv2.getWindowProperty(
                    live_window_title, cv2.WND_PROP_VISIBLE
                )
                if window_still_open < 1:
                    break

            # Read one frame from the webcam
            read_success, color_frame = webcam.read()
            if not read_success:
                messagebox.showerror("Camera Error", "Failed to read from webcam.")
                break

            # Convert to grayscale for face detection
            gray_frame = cv2.cvtColor(color_frame, cv2.COLOR_BGR2GRAY)

            # Detect all faces in the current frame
            detected_faces = face_detector.detectMultiScale(
                gray_frame,
                scaleFactor=1.2,
                minNeighbors=5,
                minSize=(100, 100)
            )

            # === PROCESS EACH DETECTED FACE ===
            for (face_x, face_y, face_w, face_h) in detected_faces:

                # Crop the face out of the grayscale frame
                face_region = gray_frame[face_y:face_y+face_h, face_x:face_x+face_w]
                # Resize to 200x200 (must match what was used during training)
                face_region = cv2.resize(face_region, (200, 200))

                # === AI PREDICTION ===
                # .predict() compares this face against all trained faces
                # and returns:
                # predicted_roll_id - the roll number of the closest match
                # confidence_score  - how DIFFERENT it is from the match
                #                     (lower = more similar = more confident)
                predicted_roll_id, confidence_score = ai_face_recognizer.predict(face_region)

                # We only trust the prediction if confidence is below 75.
                # (0 = perfect match, 100+ = probably a stranger)
                if confidence_score < 75:
                    # Convert the predicted roll ID to our clean string format
                    matched_roll_number = clean_roll_number(predicted_roll_id)

                    # Find the row in our attendance table for this roll number
                    matching_rows = attendance_table.index[
                        attendance_table['Roll_No'] == matched_roll_number
                    ].tolist()

                    if matching_rows:
                        student_row_index = matching_rows[0]

                        # Mark as Present only if not already marked
                        # (prevents duplicate beeps for the same student)
                        if attendance_table.at[student_row_index, todays_date_column] != "P":
                            attendance_table.at[student_row_index, todays_date_column] = "P"
                            play_beep_sound()          # Beep to confirm!
                            save_attendance_data(attendance_table)  # Save immediately

                        recognized_student_name = attendance_table.at[
                            student_row_index, 'Student_Name'
                        ]

                        # Draw a GREEN box around the recognized student's face
                        cv2.rectangle(
                            color_frame,
                            (face_x, face_y),
                            (face_x+face_w, face_y+face_h),
                            (0, 255, 0), 2  # Green
                        )
                        cv2.putText(
                            color_frame,
                            f"{recognized_student_name} (Present)",
                            (face_x, face_y - 10),
                            cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 0), 2
                        )
                    else:
                        # The AI recognized a face but that roll number
                        # is not in the current roster - mark as Unknown
                        cv2.rectangle(
                            color_frame,
                            (face_x, face_y),
                            (face_x+face_w, face_y+face_h),
                            (0, 0, 255), 2  # Red
                        )
                        cv2.putText(
                            color_frame, "Unknown",
                            (face_x, face_y - 10),
                            cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 0, 255), 2
                        )
                else:
                    # Confidence was too low (face too different from training data)
                    # Draw a RED box - this person is not recognized
                    cv2.rectangle(
                        color_frame,
                        (face_x, face_y),
                        (face_x+face_w, face_y+face_h),
                        (0, 0, 255), 2
                    )
                    cv2.putText(
                        color_frame, "Unknown",
                        (face_x, face_y - 10),
                        cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 0, 255), 2
                    )

            # Show a reminder text at the top of the live window
            cv2.putText(
                color_frame,
                "Please come one at a time in front of webcam, ok?",
                (10, 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 0, 255), 2
            )

            # Display the full frame (with boxes and labels drawn on it)
            cv2.imshow(live_window_title, color_frame)
            has_live_window_been_shown = True

            # Check if teacher pressed 'q' to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        # Always release the camera and re-enable buttons,
        # even if something crashed inside the loop above.
        webcam.release()
        cv2.destroyAllWindows()
        set_all_buttons_busy(False)
        update_status_label("Ready", "black")

    messagebox.showinfo("Done", "Live Attendance Stopped. Register updated.")


# ==========================================
# PART 4: END DAY (Mark Absentees & Save to Excel)
# ==========================================
# When the teacher clicks "End Day", this function:
# 1. Marks every student who was NOT seen by the camera as Absent (A).
# 2. Saves the updated data back to the original Excel/CSV master file.
# 3. Shows a summary popup with today's present/absent counts.
def end_attendance_day():
    if not check_if_roster_is_loaded():
        return

    attendance_table = load_attendance_data()
    todays_date_column = datetime.now().strftime("%d-%b-%Y")

    if todays_date_column not in attendance_table.columns:
        # If no one was marked present today at all (column doesn't exist),
        # add the column and mark EVERYONE as Absent.
        attendance_table[todays_date_column] = "A"
    else:
        # The column exists. Fill any blank cells with "A" (Absent).
        # Students marked "P" earlier will keep their "P" value.
        attendance_table[todays_date_column] = attendance_table[todays_date_column].fillna("A")
        attendance_table.loc[
            attendance_table[todays_date_column] == "", todays_date_column
        ] = "A"

    # Save the updated table to our CSV
    save_attendance_data(attendance_table)

    # Also sync the data back to the teacher's original Excel/CSV file
    try:
        if MASTER_EXCEL_FILE.endswith(".csv"):
            attendance_table.to_csv(MASTER_EXCEL_FILE, index=False)
        else:
            attendance_table.to_excel(MASTER_EXCEL_FILE, index=False)
        messagebox.showinfo(
            "Synced",
            f"All data (Present & Absent) automatically saved back to:\n"
            f"{os.path.basename(MASTER_EXCEL_FILE)}"
        )
    except Exception as save_error:
        messagebox.showerror(
            "Sync Error",
            f"Could not save back to Master File! "
            f"Please close the Excel file if it's open.\nError: {save_error}"
        )

    # Calculate today's statistics
    total_students  = len(attendance_table)
    present_count   = (attendance_table[todays_date_column] == "P").sum()
    absent_count    = (attendance_table[todays_date_column] == "A").sum()

    # Show a summary popup window
    summary_window = tk.Toplevel()
    summary_window.title("Attendance Summary")
    summary_window.geometry("400x300")
    summary_window.configure(bg="#ADD8E6")

    tk.Label(summary_window, text="Attendance Session Closed",
             font=("Helvetica", 14, "bold"), bg="#ADD8E6", fg="black").pack(pady=15)
    tk.Label(summary_window, text=f"Date: {todays_date_column}",
             font=("Helvetica", 12), bg="#ADD8E6", fg="black").pack(pady=5)
    tk.Label(summary_window, text=f"Total Students: {total_students}",
             font=("Helvetica", 12), bg="#ADD8E6", fg="black").pack(pady=5)
    tk.Label(summary_window, text=f"Total Present: {present_count}",
             font=("Helvetica", 12, "bold"), fg="#006400", bg="#ADD8E6").pack(pady=5)
    tk.Label(summary_window, text=f"Total Absent: {absent_count}",
             font=("Helvetica", 12, "bold"), fg="#8B0000", bg="#ADD8E6").pack(pady=5)
    tk.Button(summary_window, text="Close",
              font=("Helvetica", 12, "bold"),
              command=summary_window.destroy, width=15).pack(pady=20)


# ==========================================
# PART 5: ANALYZE ATTENDANCE (Bar Graphs)
# ==========================================
# Shows a bar graph of how many students were present on each day
# within a selected month and week. Great for project demonstrations!
def analyze_attendance_with_graphs():
    if not check_if_roster_is_loaded():
        return

    attendance_table = load_attendance_data()

    # Find only the date columns (ignore "Roll_No" and "Student_Name")
    # Date columns contain a "-" character, e.g. "16-Aug-2026"
    date_columns_only = [
        col for col in attendance_table.columns
        if col not in ['Roll_No', 'Student_Name'] and '-' in col
    ]

    if not date_columns_only:
        messagebox.showerror(
            "Error",
            "No attendance dates found in the database!\n"
            "Please run 'Mark Live Attendance' or 'End Day' to "
            "generate attendance dates first."
        )
        return

    # Extract unique month-year combos from the date column names
    # e.g. "16-Aug-2026" -> "Aug-2026"
    unique_months = sorted(list(set(
        [d.split('-')[1] + '-' + d.split('-')[2] for d in date_columns_only]
    )))

    # Build the analysis popup window
    analysis_window = tk.Toplevel()
    analysis_window.title("Analyze Attendance")
    analysis_window.geometry("350x250")
    analysis_window.configure(bg="#ADD8E6")

    tk.Label(analysis_window, text="Select Data to Analyze",
             font=("Helvetica", 14, "bold"), bg="#ADD8E6", fg="black").pack(pady=10)

    # Dropdown to select which month to analyze
    tk.Label(analysis_window, text="Select Month:",
             font=("Helvetica", 10, "bold"), bg="#ADD8E6", fg="black").pack()
    selected_month = tk.StringVar()
    selected_month.set(unique_months[-1])  # Default to the most recent month
    tk.OptionMenu(analysis_window, selected_month, *unique_months).pack(pady=5)

    # Dropdown to select which week within that month
    tk.Label(analysis_window, text="Select Week:",
             font=("Helvetica", 10, "bold"), bg="#ADD8E6", fg="black").pack()
    selected_week = tk.StringVar()
    week_options = [
        "Week 1 (1st-7th)",
        "Week 2 (8th-14th)",
        "Week 3 (15th-21st)",
        "Week 4 (22nd-31st)"
    ]
    selected_week.set(week_options[0])
    tk.OptionMenu(analysis_window, selected_week, *week_options).pack(pady=5)

    def draw_bar_graph():
        chosen_month = selected_month.get()
        chosen_week  = selected_week.get()

        # Filter the date columns to only those matching the
        # selected month AND the selected week's day range
        filtered_date_columns = []
        for date_col in date_columns_only:
            if chosen_month in date_col:
                try:
                    day_number = int(date_col.split('-')[0])
                    if "Week 1" in chosen_week and 1  <= day_number <= 7:
                        filtered_date_columns.append(date_col)
                    elif "Week 2" in chosen_week and 8  <= day_number <= 14:
                        filtered_date_columns.append(date_col)
                    elif "Week 3" in chosen_week and 15 <= day_number <= 21:
                        filtered_date_columns.append(date_col)
                    elif "Week 4" in chosen_week and day_number >= 22:
                        filtered_date_columns.append(date_col)
                except ValueError:
                    pass

        if not filtered_date_columns:
            messagebox.showwarning(
                "No Data",
                f"No attendance recorded for {chosen_week} of {chosen_month}."
            )
            return

        # Count how many "P" values are in each date column
        present_counts_per_day = []
        for date_col in filtered_date_columns:
            count = (attendance_table[date_col] == "P").sum()
            present_counts_per_day.append(count)

        # Draw the bar graph using Matplotlib
        plt.figure(figsize=(8, 5))
        plt.bar(filtered_date_columns, present_counts_per_day,
                color='#4682B4', edgecolor='black')
        plt.title(
            f"Attendance Analysis: {chosen_month} - {chosen_week}",
            fontsize=14, fontweight='bold'
        )
        plt.xlabel("Dates", fontsize=12, fontweight='bold')
        plt.ylabel("Total Students Present", fontsize=12, fontweight='bold')
        plt.xticks(rotation=45)

        # Write the count number on top of each bar
        for bar_index, bar_value in enumerate(present_counts_per_day):
            plt.text(bar_index, bar_value + 0.2, str(bar_value),
                     ha='center', fontweight='bold')

        plt.tight_layout()
        plt.show()

    tk.Button(analysis_window, text="Show Bar Graph",
              font=("Helvetica", 12, "bold"),
              command=draw_bar_graph, width=15).pack(pady=15)


# ==========================================
# PART 6: OPEN REGISTER (View Data as a Table)
# ==========================================
# Displays the entire attendance register in a scrollable table
# inside the app, with Present (P) shown in blue and Absent (A) in red.
def open_attendance_register():
    if not check_if_roster_is_loaded():
        return

    attendance_table = load_attendance_data()

    register_window = tk.Toplevel()
    register_window.title("Attendance Register")
    register_window.geometry("800x500")

    light_green = "#E0FFE0"
    register_window.configure(bg=light_green)

    tk.Label(register_window, text="Attendance Register",
             font=("Helvetica", 16, "bold"),
             bg=light_green, fg="black").pack(pady=10)

    # Build a scrollable frame using Canvas + Scrollbars
    # (Tkinter doesn't have a built-in scrollable frame widget,
    #  so we simulate one using a Canvas that can be scrolled)
    scroll_container = tk.Frame(register_window, bg=light_green)
    scroll_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

    canvas_area = tk.Canvas(scroll_container, bg=light_green, highlightthickness=0)
    vertical_scrollbar   = tk.Scrollbar(scroll_container, orient="vertical",   command=canvas_area.yview)
    horizontal_scrollbar = tk.Scrollbar(scroll_container, orient="horizontal",  command=canvas_area.xview)

    inner_frame = tk.Frame(canvas_area, bg=light_green)
    inner_frame.bind(
        "<Configure>",
        lambda event: canvas_area.configure(scrollregion=canvas_area.bbox("all"))
    )

    canvas_area.create_window((0, 0), window=inner_frame, anchor="nw")
    canvas_area.configure(
        yscrollcommand=vertical_scrollbar.set,
        xscrollcommand=horizontal_scrollbar.set
    )
    canvas_area.pack(side="left", fill="both", expand=True)
    vertical_scrollbar.pack(side="right",  fill="y")
    horizontal_scrollbar.pack(side="bottom", fill="x")

    all_column_names = list(attendance_table.columns)

    # Draw the header row (column titles) in bold
    for col_position, col_name in enumerate(all_column_names):
        header_cell = tk.Label(
            inner_frame, text=col_name,
            font=("Helvetica", 11, "bold"),
            bg=light_green, fg="black",
            borderwidth=1, relief="solid", width=12
        )
        header_cell.grid(row=0, column=col_position, sticky="nsew", padx=1, pady=1)

    # Draw each data row with color-coded P and A values
    for row_position, table_row in attendance_table.iterrows():
        for col_position, col_name in enumerate(all_column_names):
            cell_text   = str(table_row[col_name])
            cell_color  = "black"
            cell_weight = "normal"

            if cell_text == "P":
                cell_color  = "#00008B"   # Dark blue for Present
                cell_weight = "bold"
            elif cell_text == "A":
                cell_color  = "red"       # Red for Absent
                cell_weight = "bold"

            if cell_text == "nan":
                cell_text = ""   # Don't show "nan" for empty cells

            data_cell = tk.Label(
                inner_frame, text=cell_text,
                font=("Helvetica", 10, cell_weight),
                bg=light_green, fg=cell_color,
                borderwidth=1, relief="solid", width=12
            )
            data_cell.grid(
                row=row_position + 1, column=col_position,
                sticky="nsew", padx=1, pady=1
            )


# ==========================================
# PART 7: TEST CAMERA (Diagnostic Tool)
# ==========================================
# A simple self-contained check to see if the webcam works.
# Useful to run before a class session to confirm the camera is ready.
# Completely separate from face recognition - just tests open + read.
def run_camera_diagnostic_test():
    current_os = platform.system()

    update_status_label("Testing camera...", "blue")
    set_all_buttons_busy(True)

    try:
        webcam = open_webcam()
        camera_opened_successfully = webcam.isOpened()

        frame_read_successfully = False
        frame_size_description  = "N/A"

        if camera_opened_successfully:
            frame_read_successfully, test_frame = webcam.read()
            if frame_read_successfully:
                frame_height, frame_width = test_frame.shape[:2]
                frame_size_description = f"{frame_width} x {frame_height} pixels"

        webcam.release()
    finally:
        set_all_buttons_busy(False)
        update_status_label("Ready", "black")

    # Show the results in a popup window
    result_window = tk.Toplevel()
    result_window.title("Camera Test Results")
    result_window.geometry("400x330")
    light_blue = "#ADD8E6"
    result_window.configure(bg=light_blue)

    tk.Label(result_window, text="Camera Diagnostic Results",
             font=("Helvetica", 14, "bold"), bg=light_blue, fg="black").pack(pady=15)

    tk.Label(result_window, text=f"Operating System: {current_os}",
             font=("Helvetica", 11), bg=light_blue, fg="black").pack(pady=3)

    opened_color = "#006400" if camera_opened_successfully else "#8B0000"
    opened_text  = "YES"     if camera_opened_successfully else "NO"
    tk.Label(result_window, text=f"Camera Opened: {opened_text}",
             font=("Helvetica", 11, "bold"),
             bg=light_blue, fg=opened_color).pack(pady=3)

    read_color = "#006400" if frame_read_successfully else "#8B0000"
    read_text  = "YES"     if frame_read_successfully else "NO"
    tk.Label(result_window, text=f"Frame Read Successfully: {read_text}",
             font=("Helvetica", 11, "bold"),
             bg=light_blue, fg=read_color).pack(pady=3)

    tk.Label(result_window, text=f"Frame Size: {frame_size_description}",
             font=("Helvetica", 11), bg=light_blue, fg="black").pack(pady=3)

    if camera_opened_successfully and frame_read_successfully:
        verdict_text  = "Your camera works fine!\nRegistration and Live Attendance should work."
        verdict_color = "#006400"
    else:
        verdict_text  = (
            "Camera could not be used.\n\n"
            "WINDOWS: Settings > Privacy & Security > Camera\n"
            "Allow desktop apps to access camera.\n\n"
            "MAC: System Settings > Privacy & Security > Camera\n"
            "Make sure Terminal is allowed.\n\n"
            "Also close Zoom, FaceTime, Teams, or similar apps."
        )
        verdict_color = "#8B0000"

    tk.Label(result_window, text=verdict_text,
             font=("Helvetica", 11), bg=light_blue,
             fg=verdict_color, justify="center").pack(pady=15)

    tk.Button(result_window, text="Close",
              font=("Helvetica", 12, "bold"),
              command=result_window.destroy, width=15).pack(pady=10)


# ==========================================
# PART 8: USER INTERFACE (Main Window Design)
# ==========================================
# This function builds the entire visual window that the teacher sees.
# It uses Tkinter to create a window with buttons for each feature.
def run_user_interface():
    # These are declared global because we need to assign to them here
    # and have the new values be visible to all other functions.
    global main_window, status_label, all_menu_buttons

    # Create the main application window
    main_window = tk.Tk()
    main_window.title("AI Biometric Attendance System")
    main_window.geometry("800x760")

    # Hook our custom error handler into Tkinter.
    # This ensures that ANY error anywhere in the app shows a popup
    # instead of silently doing nothing when a button is clicked.
    main_window.report_callback_exception = handle_unexpected_error

    light_blue = "#ADD8E6"
    main_window.configure(bg=light_blue)

    # Use the "clam" theme for ttk buttons.
    # The DEFAULT Tkinter theme on Mac and Windows ignores custom
    # button colors, making all buttons look flat, grey, and "dead".
    # The "clam" theme respects our custom colors on ALL operating systems,
    # so buttons look consistent and clearly clickable everywhere.
    button_style = ttk.Style(main_window)
    button_style.theme_use("clam")

    # Style for normal blue menu buttons
    button_style.configure(
        "Menu.TButton",
        font=("Helvetica", 14, "bold"), padding=12,
        background="#4A7FBF", foreground="white", borderwidth=0
    )
    button_style.map(
        "Menu.TButton",
        background=[("disabled", "#B0B0B0"), ("active", "#3E6FA8")],
        foreground=[("disabled", "#E8E8E8"), ("!disabled", "white")]
    )

    # Style for the red "Test Camera" button (visual distinction)
    button_style.configure(
        "Danger.TButton",
        font=("Helvetica", 14, "bold"), padding=12,
        background="#C0392B", foreground="white", borderwidth=0
    )
    button_style.map(
        "Danger.TButton",
        background=[("disabled", "#B0B0B0"), ("active", "#A5311F")],
        foreground=[("disabled", "#E8E8E8"), ("!disabled", "white")]
    )

    # Create a full-window background frame
    background_frame = tk.Frame(main_window, bg=light_blue)
    background_frame.pack(fill=tk.BOTH, expand=True)

    # Center all content in the middle of the window
    center_container = tk.Frame(background_frame, bg=light_blue)
    center_container.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

    # Title labels
    tk.Label(center_container, text="AI ATTENDANCE SYSTEM",
             font=("Helvetica", 28, "bold"), bg=light_blue, fg="black").pack(pady=10)
    tk.Label(center_container, text="(CBSE Class 12 AI Project)",
             font=("Helvetica", 18), bg=light_blue, fg="black").pack(pady=10)

    # Status label - shows "Ready" normally, or "Opening camera..." etc.
    status_label = tk.Label(
        center_container, text="Ready",
        font=("Helvetica", 11, "italic"), bg=light_blue, fg="black"
    )
    status_label.pack(pady=(0, 10))

    # Reset the button list (important if UI is rebuilt)
    all_menu_buttons = []

    # Helper to create a button and add it to all_menu_buttons list
    def add_button(button_text, button_command, style_name="Menu.TButton"):
        new_button = ttk.Button(
            center_container,
            text=button_text,
            command=button_command,
            width=35,
            style=style_name,
            cursor="hand2"   # Shows a hand pointer on hover
        )
        new_button.pack(pady=8)
        all_menu_buttons.append(new_button)
        return new_button

    # Create all 7 menu buttons, each connected to its function
    add_button("[0] Load Class Roster (Excel)",      browse_and_load_roster_file)
    add_button("[1] Capture Face Photo / Register",  register_student)
    add_button("[2] Mark Live Attendance",           mark_live_attendance)
    add_button("[3] End Day (Mark Absents)",         end_attendance_day)
    add_button("[4] Analyze Attendance (Graphs)",    analyze_attendance_with_graphs)
    add_button("[5] Open Register (View Data)",      open_attendance_register)
    add_button("[6] Test Camera",                    run_camera_diagnostic_test,
               style_name="Danger.TButton")

    # Start the Tkinter event loop.
    # This keeps the window open and responsive, waiting for button clicks.
    main_window.mainloop()


if __name__ == "__main__":
    run_user_interface()
