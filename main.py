from flask import Flask, render_template, request, redirect, url_for, session, flash
import sqlite3
import os
from datetime import datetime,timedelta
app = Flask(__name__)
app.secret_key = "supersecretkey"  # change this to something secure

DB_FILE = "web.db"

def get_db_connection():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn

# --- Initialize DB and create admin if not exists ---
def init_db():
    if not os.path.exists(DB_FILE):
        conn = get_db_connection()
        conn.execute("""
            CREATE TABLE users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL
            )
        """)
        # Create admin account (id=1, username='admin')
        conn.execute("INSERT INTO users (id, username, password) VALUES (?, ?, ?)",
                     (1, 'admin', 'adminpass'))  # replace 'adminpass' with your password
        conn.commit()
        conn.close()

init_db()

# --- Helper ---
def is_admin():
    return session.get("username") == "admin" and session.get("user_id") == 1

# --- ROUTES ---
@app.route("/")
def index():
    if "user_id" in session:
        return redirect(url_for("home"))
    return redirect(url_for("login"))

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        conn = get_db_connection()
        user = conn.execute(
            "SELECT * FROM users WHERE username = ?",
            (username,)
        ).fetchone()
        conn.close()

        print("Attempting login for:", username)
        print("User fetched from DB:", user)  # debug

        if user is None:
            flash("Username not found!", "danger")
        elif user["password"] != password:
            flash("Incorrect password!", "danger")
        else:
            session["user_id"] = int(user["id"])
            session["username"] = user["username"]
            return redirect(url_for("home"))

    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        conn = get_db_connection()
        try:
            conn.execute(
                "INSERT INTO users (username, password) VALUES (?, ?)",
                (username, password)
            )
            conn.commit()
            flash("Account created successfully! Please log in.", "success")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("Username already exists!", "danger")
        finally:
            conn.close()

    return render_template("register.html")

@app.route("/home")
def home():
    if "user_id" not in session:
        return redirect(url_for("login"))

    conn = get_db_connection()
    pb_row = conn.execute(
        "SELECT MAX(score) as personal_best FROM total_scores t "
        "JOIN games g ON t.game_id = g.game_id WHERE g.user_id = ?",
        (session["user_id"],)
    ).fetchone()
    personal_best = pb_row["personal_best"] if pb_row["personal_best"] is not None else 0
    conn.close()

    return render_template(
        "index.html",
        username=session["username"],
        user_id=session["user_id"],
        is_admin=is_admin(),
        personal_best=personal_best
    )

from datetime import datetime, timedelta
from flask import render_template, request

@app.route("/view-stats")
def view_stats():
    if "user_id" not in session:
        return redirect(url_for("login"))

    history = request.args.get("history", "all")
    user_id = session["user_id"]
    now = datetime.now()

    conn = get_db_connection()

    # 1️⃣ Fetch all games for user
    games_raw = conn.execute("""
        SELECT g.game_id, g.game_date, t.score
        FROM games g
        JOIN total_scores t ON g.game_id = t.game_id
        WHERE g.user_id = ?
        ORDER BY g.game_date DESC
    """, (user_id,)).fetchall()

    # 2️⃣ Convert game_date strings to datetime objects for filtering
    all_games = []
    for g in games_raw:
        try:
            game_dt = datetime.strptime(g["game_date"], "%d%m%y")
        except ValueError:
            continue  # skip invalid dates
        all_games.append({
            "game_id": g["game_id"],
            "game_date": g["game_date"],
            "game_dt": game_dt,
            "score": g["score"]
        })

    # 3️⃣ Filter by history selection
    if history == "1week":
        cutoff = now - timedelta(days=7)
        games_filtered = [g for g in all_games if g["game_dt"] >= cutoff]
    elif history == "1month":
        cutoff = now - timedelta(days=30)
        games_filtered = [g for g in all_games if g["game_dt"] >= cutoff]
    else:
        games_filtered = all_games

    # 4️⃣ Get games in past month for "How addicted are you?"
    one_month_ago = now - timedelta(days=30)
    games_past_month = [g for g in all_games if g["game_dt"] >= one_month_ago]
    num_games_this_month = len(games_past_month)

    # 5️⃣ Average score of last 10 games
    last_10_games = all_games[:10]
    avg_score_last_10 = round(
        sum(g["score"] for g in last_10_games)/len(last_10_games), 1
    ) if last_10_games else 0

    # 6️⃣ Collect frames and compute strike/spare %
    games_display = []
    total_frames = 0
    total_strikes = 0
    total_spares = 0

    for g in games_filtered:
        frames = conn.execute("""
            SELECT frame_number, pins_knocked
            FROM frames
            WHERE game_id = ?
            ORDER BY frame_number ASC
        """, (g["game_id"],)).fetchall()
        frame_vals = [f["pins_knocked"] for f in frames]

        # Count strikes and spares for last 10 games
        if g in last_10_games:
            for f in frame_vals:
                if "X" in f.upper():
                    total_strikes += 1
                    total_frames += 1
                elif "/" in f:
                    total_spares += 1
                    total_frames += 1
                elif f:  # normal numeric frame
                    total_frames += 1

        games_display.append({
            "game_date": g["game_date"],
            "frames": frame_vals,
            "score": g["score"]
        })

    strike_percentage = round(total_strikes / total_frames * 100, 1) if total_frames else 0
    spare_percentage = round(total_spares / total_frames * 100, 1) if total_frames else 0

    conn.close()

    return render_template(
        "stats.html",
        games=games_display,
        username=session["username"],
        strike_percentage=strike_percentage,
        spare_percentage=spare_percentage,
        games_past_month=num_games_this_month,
        avg_score_last_10=avg_score_last_10,
        history=history
    )




ALLOWED_CHARS = set("123456789-/X")  # allowed characters per frame

@app.route("/add-game", methods=["GET", "POST"])
def add_game():
    if "user_id" not in session:
        return redirect(url_for("login"))

    message = ""
    frames_values = [""] * 10  # store inputs to refill form after validation

    if request.method == "POST":
        frames_values = [request.form.get(f"frame{i}", "").strip().upper() for i in range(1, 11)]
        invalid_frames = []
        valid = True

        # Validate each frame individually
        for i, val in enumerate(frames_values, start=1):
            if not val:
                invalid_frames.append(i)
                continue
            # Check allowed characters
            if not all(c in ALLOWED_CHARS for c in val):
                invalid_frames.append(i)
                continue
            # Check length rules
            if i < 10:
                if val == "X" and len(val) > 1:
                    invalid_frames.append(i)
                elif len(val) > 2:
                    invalid_frames.append(i)
            else:  # frame 10
                if len(val) > 3:
                    invalid_frames.append(i)

        # Validate total score
        try:
            total_score = int(request.form.get("total_score", ""))
            if total_score < 0 or total_score > 300:
                valid = False
                message = "Total score must be between 0 and 300."
        except ValueError:
            valid = False
            message = "Total score must be an integer."

        if invalid_frames:
            valid = False
            message = f"Invalid input in frame(s): {', '.join(map(str, invalid_frames))}. Only characters 1-9, /, -, X are allowed. Re-enter those frames."

        # Insert into DB if all valid
        if valid:
            try:
                conn = get_db_connection()
                cursor = conn.cursor()

                # Store current date as string DDMMYY
                game_date = datetime.now().strftime("%d%m%y")

                cursor.execute(
                    "INSERT INTO games (user_id, game_date) VALUES (?, ?)",
                    (session["user_id"], game_date)
                )
                game_id = cursor.lastrowid

                # Insert frames
                for idx, val in enumerate(frames_values, start=1):
                    cursor.execute(
                        "INSERT INTO frames (game_id, frame_number, pins_knocked) VALUES (?, ?, ?)",
                        (game_id, idx, val)
                    )

                # Insert total score
                cursor.execute(
                    "INSERT INTO total_scores (game_id, score) VALUES (?, ?)",
                    (game_id, total_score)
                )

                conn.commit()
                conn.close()

                message = "Game successfully recorded!"
                frames_values = [""] * 10  # clear form after success
            except Exception as e:
                message = f"Error saving game: {str(e)}"

    return render_template("entry.html", message=message, frames_values=frames_values)



# --- EDIT DB PAGE ---
@app.route("/edit-db", methods=["GET", "POST"])
def edit_db():
    if "user_id" not in session:
        return redirect(url_for("login"))
    if not is_admin():
        flash("Unauthorized access!", "danger")
        return redirect(url_for("home"))

    sql_command = ""
    output = ""
    output_rows = None
    output_columns = None

    if request.method == "POST":
        sql_command = request.form.get("sql_command", "").strip()
        if sql_command:
            try:
                conn = get_db_connection()
                cursor = conn.cursor()
                cursor.execute(sql_command)

                if sql_command.lower().startswith("select"):
                    rows = cursor.fetchall()
                    if rows:
                        output_rows = [dict(row) for row in rows]
                        output_columns = output_rows[0].keys()
                    else:
                        output = "Query returned no results."
                else:
                    conn.commit()
                    output = f"Command executed successfully: {sql_command}"

                conn.close()
            except Exception as e:
                output = f"Error: {str(e)}"

    return render_template(
        "db.html",
        sql_command=sql_command,
        output=output,
        output_rows=output_rows,
        output_columns=output_columns
    )


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

if __name__ == "__main__":
    app.run(debug=True)



