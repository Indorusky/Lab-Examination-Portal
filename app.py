import ast, base64, difflib, hashlib, io, json, os, random, secrets, smtplib, sqlite3, subprocess, sys, tempfile, time
from datetime import datetime, timedelta
from email.message import EmailMessage
from functools import wraps
from flask import Flask, flash, g, jsonify, redirect, render_template, request, send_file, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

try:
    import numpy as np
except Exception:
    np = None

try:
    import cv2
    import face_recognition
    FACE_AUTH_AVAILABLE = True
except Exception:
    cv2 = None
    face_recognition = None
    FACE_AUTH_AVAILABLE = False

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
if load_dotenv:
    load_dotenv(os.path.join(BASE_DIR, '.env'))
else:
    # Fallback parser when python-dotenv is unavailable.
    env_path = os.path.join(BASE_DIR, '.env')
    if os.path.exists(env_path):
        try:
            with open(env_path, 'r', encoding='utf-8') as fh:
                for raw_line in fh:
                    line = raw_line.strip()
                    if not line or line.startswith('#') or '=' not in line:
                        continue
                    key, value = line.split('=', 1)
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    if key and key not in os.environ:
                        os.environ[key] = value
        except Exception:
            pass
DATABASE_PATH = os.path.join(BASE_DIR, 'database.db')
QUESTIONS_JSON_PATH = os.path.join(BASE_DIR, 'questions.json')



MAJOR_MARKS = 50
MINOR_MARKS = 20
VIVA_MAX_MARKS = 30
VIVA_QUESTIONS = 5
CODE_TIMEOUT_SECONDS = 5
CODING_EXAM_DURATION_SECONDS = 60 * 60
SUBJECTS = ['DBMS', 'Operating Systems', 'Machine Learning', 'Computer Networks']
DIFFICULTIES = ['EASY', 'MEDIUM', 'HARD']
ROLES = ['student', 'admin']
FACE_MATCH_TOLERANCE = 0.5
PASS_THRESHOLD = 40
OTP_LENGTH = 4
OTP_VALID_MINUTES = 5
MAX_PROCTORING_WARNINGS = 3
MAX_IDENTITY_FAILURES = 2
PROCTORING_EVENT_COOLDOWN_SECONDS = 3
FACE_ABSENCE_GRACE_SECONDS = 10
CSRF_EXEMPT_ENDPOINTS = {'static'}
BLOCKED_CODE_IMPORTS = {
    'ctypes', 'importlib', 'inspect', 'multiprocessing', 'os', 'pathlib', 'pickle',
    'shutil', 'signal', 'socket', 'subprocess', 'sys', 'threading',
}
BLOCKED_CODE_CALLS = {'compile', 'eval', 'exec', 'open', '__import__', 'breakpoint'}
MAIN_ADMIN_EMAIL = os.getenv('MAIN_ADMIN_EMAIL', 'admin@example.com').strip().lower()

app = Flask(__name__)
app.secret_key = os.getenv('FLASK_SECRET_KEY', 'dev-secret-change-me')
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
app.config['SESSION_COOKIE_SECURE'] = os.getenv('SESSION_COOKIE_SECURE', '0').strip() == '1'

def open_db():
    conn = sqlite3.connect(DATABASE_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA foreign_keys = ON')
    conn.execute('PRAGMA journal_mode = WAL')
    conn.execute('PRAGMA synchronous = NORMAL')
    conn.execute('PRAGMA busy_timeout = 30000')
    return conn

def get_db():
    if 'db' not in g:
        g.db = open_db()
    return g.db

def is_db_busy_error(ex):
    msg = str(ex).lower()
    return 'database is locked' in msg or 'database is busy' in msg

def execute_write_with_retry(sql, params=(), many=False, retries=10, base_sleep=0.2):
    """
    Execute write statements with short retries for transient SQLite lock contention.
    Returns cursor for single execute, None for executemany.
    """
    for attempt in range(retries):
        db = open_db()
        try:
            if many:
                db.executemany(sql, params)
                db.commit()
                return None
            cur = db.execute(sql, params)
            lastrowid = cur.lastrowid
            db.commit()
            return lastrowid
        except sqlite3.OperationalError as ex:
            if not is_db_busy_error(ex) or attempt == retries - 1:
                raise
            try:
                db.rollback()
            except Exception:
                pass
            time.sleep(base_sleep * (attempt + 1))
        finally:
            db.close()

@app.teardown_appcontext
def close_db(_error):
    db = g.pop('db', None)
    if db:
        db.close()

def init_db():
    db = open_db(); c = db.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL DEFAULT 'student')""")
    c.execute('PRAGMA table_info(users)')
    cols = [r[1] for r in c.fetchall()]
    if 'role' not in cols:
        c.execute("ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'student'")
        c.execute("UPDATE users SET role='student' WHERE role IS NULL OR role='' ")
    if 'face_encoding' not in cols:
        c.execute("ALTER TABLE users ADD COLUMN face_encoding BLOB")
    if 'voice_embedding' not in cols:
        c.execute("ALTER TABLE users ADD COLUMN voice_embedding BLOB")
    if 'is_main_admin' not in cols:
        c.execute("ALTER TABLE users ADD COLUMN is_main_admin INTEGER NOT NULL DEFAULT 0")
    if 'admin_approval_status' not in cols:
        c.execute("ALTER TABLE users ADD COLUMN admin_approval_status TEXT NOT NULL DEFAULT 'approved'")
    c.execute(
        """
        UPDATE users
        SET admin_approval_status = 'approved'
        WHERE admin_approval_status IS NULL OR TRIM(admin_approval_status) = ''
        """
    )
    c.execute(
        """
        UPDATE users
        SET admin_approval_status = 'approved'
        WHERE role = 'student'
        """
    )
    c.execute(
        """
        UPDATE users
        SET admin_approval_status = 'approved'
        WHERE role = 'admin' AND admin_approval_status NOT IN ('approved','pending','rejected')
        """
    )
    # Enforce a single head-admin identity by email.
    c.execute("UPDATE users SET is_main_admin=0 WHERE role='admin'")
    c.execute(
        """
        UPDATE users
        SET is_main_admin=1, admin_approval_status='approved'
        WHERE role='admin' AND LOWER(email)=?
        """,
        (MAIN_ADMIN_EMAIL,),
    )

    c.execute("""CREATE TABLE IF NOT EXISTS user_faces (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL UNIQUE,
        face_encoding BLOB NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE)""")
    # Backfill legacy face encodings into users table for unified biometric lookup.
    c.execute(
        """
        UPDATE users
        SET face_encoding = (
            SELECT uf.face_encoding FROM user_faces uf WHERE uf.user_id = users.id
        )
        WHERE face_encoding IS NULL AND EXISTS (
            SELECT 1 FROM user_faces uf2 WHERE uf2.user_id = users.id
        )
        """
    )

    c.execute("""CREATE TABLE IF NOT EXISTS questions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        subject TEXT,difficulty TEXT,question TEXT,keywords TEXT,
        question_type TEXT DEFAULT 'MCQ',
        options TEXT,
        correct_answer TEXT)""")
    c.execute('PRAGMA table_info(questions)')
    qcols = [r[1] for r in c.fetchall()]
    if 'question_type' not in qcols:
        c.execute("ALTER TABLE questions ADD COLUMN question_type TEXT DEFAULT 'MCQ'")
    if 'options' not in qcols:
        c.execute("ALTER TABLE questions ADD COLUMN options TEXT")
    if 'correct_answer' not in qcols:
        c.execute("ALTER TABLE questions ADD COLUMN correct_answer TEXT")

    c.execute("""CREATE TABLE IF NOT EXISTS coding_questions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        subject TEXT,difficulty TEXT,title TEXT,description TEXT,marks INTEGER,test_cases TEXT,
        sample_input TEXT,sample_output TEXT)""")
    c.execute('PRAGMA table_info(coding_questions)')
    coding_cols = [r[1] for r in c.fetchall()]
    if 'difficulty' not in coding_cols:
        c.execute("ALTER TABLE coding_questions ADD COLUMN difficulty TEXT DEFAULT 'MEDIUM'")
    if 'sample_input' not in coding_cols:
        c.execute("ALTER TABLE coding_questions ADD COLUMN sample_input TEXT")
    if 'sample_output' not in coding_cols:
        c.execute("ALTER TABLE coding_questions ADD COLUMN sample_output TEXT")

    c.execute("""CREATE TABLE IF NOT EXISTS exam_results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,subject TEXT,coding_score INTEGER,viva_score INTEGER,total_score INTEGER,plagiarism_flag INTEGER DEFAULT 0,date TEXT,
        FOREIGN KEY(user_id) REFERENCES users(id))""")
    c.execute('PRAGMA table_info(exam_results)')
    result_cols = [r[1] for r in c.fetchall()]
    if 'plagiarism_flag' not in result_cols:
        c.execute("ALTER TABLE exam_results ADD COLUMN plagiarism_flag INTEGER DEFAULT 0")
    if 'seed_value' not in result_cols:
        c.execute("ALTER TABLE exam_results ADD COLUMN seed_value TEXT")
    if 'coding_major_score' not in result_cols:
        c.execute("ALTER TABLE exam_results ADD COLUMN coding_major_score INTEGER DEFAULT 0")
    if 'coding_minor_score' not in result_cols:
        c.execute("ALTER TABLE exam_results ADD COLUMN coding_minor_score INTEGER DEFAULT 0")
    if 'weak_areas' not in result_cols:
        c.execute("ALTER TABLE exam_results ADD COLUMN weak_areas TEXT")
    if 'proctoring_status' not in result_cols:
        c.execute("ALTER TABLE exam_results ADD COLUMN proctoring_status TEXT DEFAULT 'clear'")
    if 'termination_reason' not in result_cols:
        c.execute("ALTER TABLE exam_results ADD COLUMN termination_reason TEXT")
    if 'warning_count' not in result_cols:
        c.execute("ALTER TABLE exam_results ADD COLUMN warning_count INTEGER DEFAULT 0")

    c.execute("""CREATE TABLE IF NOT EXISTS exam_schedules (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id INTEGER NOT NULL,
        subject TEXT NOT NULL,
        start_time TEXT NOT NULL,
        end_time TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'scheduled',
        reminder_sent_at TEXT,
        created_at TEXT NOT NULL,
        FOREIGN KEY(student_id) REFERENCES users(id))""")
    c.execute('PRAGMA table_info(exam_schedules)')
    schedule_cols = [r[1] for r in c.fetchall()]
    if 'reminder_sent_at' not in schedule_cols:
        c.execute("ALTER TABLE exam_schedules ADD COLUMN reminder_sent_at TEXT")

    c.execute("""CREATE TABLE IF NOT EXISTS coding_submissions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        subject TEXT,
        coding_question_id INTEGER,
        question_title TEXT,
        marks INTEGER,
        passed_cases INTEGER,
        total_cases INTEGER,
        obtained_score INTEGER,
        submitted_code TEXT,
        case_results TEXT,
        similarity_percent REAL DEFAULT 0,
        plagiarism_flag INTEGER DEFAULT 0,
        date TEXT,
        FOREIGN KEY(user_id) REFERENCES users(id),
        FOREIGN KEY(coding_question_id) REFERENCES coding_questions(id))""")
    c.execute('PRAGMA table_info(coding_submissions)')
    submission_cols = [r[1] for r in c.fetchall()]
    if 'case_results' not in submission_cols:
        c.execute("ALTER TABLE coding_submissions ADD COLUMN case_results TEXT")
    if 'similarity_percent' not in submission_cols:
        c.execute("ALTER TABLE coding_submissions ADD COLUMN similarity_percent REAL DEFAULT 0")
    if 'plagiarism_flag' not in submission_cols:
        c.execute("ALTER TABLE coding_submissions ADD COLUMN plagiarism_flag INTEGER DEFAULT 0")

    c.execute("""CREATE TABLE IF NOT EXISTS viva_attempts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        subject TEXT NOT NULL,
        question_id INTEGER,
        question_text TEXT NOT NULL,
        selected_answer TEXT,
        correct_answer TEXT,
        is_correct INTEGER NOT NULL DEFAULT 0,
        date TEXT NOT NULL,
        FOREIGN KEY(user_id) REFERENCES users(id),
        FOREIGN KEY(question_id) REFERENCES questions(id))""")

    c.execute("""CREATE TABLE IF NOT EXISTS proctoring_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        schedule_id INTEGER,
        subject TEXT,
        page TEXT,
        event_type TEXT NOT NULL,
        severity TEXT NOT NULL DEFAULT 'info',
        details TEXT,
        created_at TEXT NOT NULL,
        FOREIGN KEY(user_id) REFERENCES users(id),
        FOREIGN KEY(schedule_id) REFERENCES exam_schedules(id))""")

    c.execute("""CREATE TABLE IF NOT EXISTS results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,subject TEXT,average_score REAL,date TEXT,
        FOREIGN KEY(user_id) REFERENCES users(id))""")
    db.commit(); db.close()

def seed_viva_if_empty():
    db = open_db(); c = db.cursor(); c.execute('BEGIN IMMEDIATE')
    if c.execute('SELECT COUNT(*) FROM questions').fetchone()[0] > 0:
        db.commit(); db.close(); return
    if not os.path.exists(QUESTIONS_JSON_PATH):
        db.commit(); db.close(); return
    payload = json.load(open(QUESTIONS_JSON_PATH, 'r', encoding='utf-8'))
    # Build answer pools first so fallback options can use real distractors.
    answer_pool_by_sd = {}
    answer_pool_by_subject = {}
    global_answer_pool = []
    for s, dm in payload.items():
        for d, items in dm.items():
            for it in items:
                kws_list = it.get('keywords', []) or ([it.get('correct_answer')] if it.get('correct_answer') else [])
                if not isinstance(kws_list, list):
                    kws_list = [str(kws_list)]
                candidate = str(it.get('correct_answer', '')).strip() if it.get('correct_answer') else ''
                if not candidate:
                    for kw in kws_list:
                        kw = str(kw).strip()
                        if kw:
                            candidate = kw
                            break
                if not candidate:
                    continue
                sd_key = (s, d.upper())
                answer_pool_by_sd.setdefault(sd_key, set()).add(candidate)
                answer_pool_by_subject.setdefault(s, set()).add(candidate)
                global_answer_pool.append(candidate)

    ins = []
    for s, dm in payload.items():
        for d, items in dm.items():
            for it in items:
                q = str(it.get('question','')).strip()
                if not q: continue
                kws_list = it.get('keywords', []) or ([it.get('correct_answer')] if it.get('correct_answer') else [])
                if not isinstance(kws_list, list):
                    kws_list = [str(kws_list)]
                kws_list = [str(k).strip() for k in kws_list if str(k).strip()]
                correct = str(it.get('correct_answer', '')).strip() if it.get('correct_answer') else (kws_list[0] if kws_list else 'Correct Option')
                opts = it.get('options', [])
                if not isinstance(opts, list) or len(opts) < 2:
                    sd_pool = list(answer_pool_by_sd.get((s, d.upper()), set()))
                    subj_pool = list(answer_pool_by_subject.get(s, set()))
                    distractor_pool = [x for x in (sd_pool + subj_pool + global_answer_pool) if x and x != correct]
                    unique_distractors = []
                    for x in distractor_pool:
                        if x not in unique_distractors:
                            unique_distractors.append(x)
                    random.shuffle(unique_distractors)
                    opts = [correct] + unique_distractors[:3]
                    while len(opts) < 4:
                        opts.append(f"{correct} ({len(opts) + 1})")
                opts = [str(o).strip() for o in opts if str(o).strip()]
                if correct not in opts:
                    opts.insert(0, correct)
                kws = correct
                ins.append((s, d.upper(), q, kws, 'MCQ', json.dumps(opts), correct))
    if ins:
        c.executemany(
            'INSERT INTO questions (subject,difficulty,question,keywords,question_type,options,correct_answer) VALUES (?,?,?,?,?,?,?)',
            ins
        )
    db.commit(); db.close()

def normalize_questions_to_mcq():
    """
    Force viva bank to MCQ-only by converting any legacy theory rows.
    """
    db = open_db(); c = db.cursor()
    all_rows = c.execute(
        """
        SELECT id, subject, difficulty, correct_answer
        FROM questions
        """
    ).fetchall()
    answer_pool_by_sd = {}
    answer_pool_by_subject = {}
    global_answer_pool = []
    for r in all_rows:
        ans = (r['correct_answer'] or '').strip()
        if not ans:
            continue
        sd_key = ((r['subject'] or '').strip(), (r['difficulty'] or '').strip().upper())
        answer_pool_by_sd.setdefault(sd_key, set()).add(ans)
        answer_pool_by_subject.setdefault((r['subject'] or '').strip(), set()).add(ans)
        global_answer_pool.append(ans)

    rows = c.execute(
        """
        SELECT id, subject, difficulty, keywords, question_type, options, correct_answer
        FROM questions
        """
    ).fetchall()
    for r in rows:
        qid = r['id']
        subject = (r['subject'] or '').strip()
        difficulty = (r['difficulty'] or '').strip().upper()
        qtype = (r['question_type'] or '').strip().upper()
        opts = r['options']
        corr = (r['correct_answer'] or '').strip()
        parsed_opts = []
        if opts:
            try:
                parsed_opts = json.loads(opts)
                if not isinstance(parsed_opts, list):
                    parsed_opts = []
            except json.JSONDecodeError:
                parsed_opts = []
        placeholder_present = any(str(o).strip().lower().startswith('option ') for o in parsed_opts)
        if qtype == 'MCQ' and parsed_opts and corr and not placeholder_present:
            if corr not in [str(o).strip() for o in parsed_opts]:
                parsed_opts.insert(0, corr)
                parsed_opts = [str(o).strip() for o in parsed_opts if str(o).strip()]
                unique_opts = []
                for o in parsed_opts:
                    if o not in unique_opts:
                        unique_opts.append(o)
                c.execute(
                    "UPDATE questions SET options=?, correct_answer=?, keywords=? WHERE id=?",
                    (json.dumps(unique_opts[:4]), corr, corr, qid),
                )
            continue
        kw = (r['keywords'] or '').split(',')[0].strip()
        corr = corr or kw or 'Correct Option'
        sd_pool = list(answer_pool_by_sd.get((subject, difficulty), set()))
        subj_pool = list(answer_pool_by_subject.get(subject, set()))
        distractor_pool = [x for x in (sd_pool + subj_pool + global_answer_pool) if x and x != corr]
        unique_distractors = []
        for x in distractor_pool:
            if x not in unique_distractors:
                unique_distractors.append(x)
        random.shuffle(unique_distractors)
        options = [corr] + unique_distractors[:3]
        while len(options) < 4:
            options.append(f"{corr} ({len(options) + 1})")
        c.execute(
            """
            UPDATE questions
            SET question_type='MCQ', options=?, correct_answer=?, keywords=?
            WHERE id=?
            """,
            (json.dumps(options), corr, corr, qid),
        )
    db.commit(); db.close()

def seed_coding_if_empty():
    db = open_db(); c = db.cursor(); c.execute('BEGIN IMMEDIATE')
    if c.execute('SELECT COUNT(*) FROM coding_questions').fetchone()[0] > 0:
        db.commit(); db.close(); return
    rows = [
        ('DBMS','MEDIUM','Factorial Calculator','Read an integer n and print n!.',50,json.dumps([{'input':'5','output':'120'},{'input':'3','output':'6'},{'input':'0','output':'1'},{'input':'1','output':'1'},{'input':'6','output':'720'}]),'5','120'),
        ('DBMS','EASY','Sum of Two Numbers','Read two integers and print sum.',20,json.dumps([{'input':'2 3','output':'5'},{'input':'10 15','output':'25'},{'input':'-1 5','output':'4'},{'input':'0 0','output':'0'}]),'2 3','5'),
        ('Operating Systems','MEDIUM','Count Vowels','Read one line and print vowel count.',50,json.dumps([{'input':'operating','output':'4'},{'input':'SYSTEM','output':'1'},{'input':'rhythm','output':'0'},{'input':'aeiou','output':'5'},{'input':'kernel mode','output':'4'}]),'operating','4'),
        ('Operating Systems','EASY','Maximum of Two','Read two integers and print larger.',20,json.dumps([{'input':'4 9','output':'9'},{'input':'10 2','output':'10'},{'input':'-1 -5','output':'-1'},{'input':'7 7','output':'7'}]),'4 9','9'),
        ('Machine Learning','MEDIUM','Mean of Numbers','Read n and then n integers. Print integer mean.',50,json.dumps([{'input':'5\n2 4 6 8 10','output':'6'},{'input':'4\n1 1 1 1','output':'1'},{'input':'3\n5 10 15','output':'10'},{'input':'2\n7 8','output':'7'},{'input':'1\n9','output':'9'}]),'5\n2 4 6 8 10','6'),
        ('Machine Learning','EASY','Even or Odd','Read integer and print EVEN/ODD.',20,json.dumps([{'input':'4','output':'EVEN'},{'input':'7','output':'ODD'},{'input':'0','output':'EVEN'},{'input':'11','output':'ODD'}]),'4','EVEN'),
        ('Computer Networks','MEDIUM','Reverse Words','Read one line and print words reversed.',50,json.dumps([{'input':'hello world','output':'world hello'},{'input':'tcp udp','output':'udp tcp'},{'input':'single','output':'single'},{'input':'a b c','output':'c b a'},{'input':'packet loss','output':'loss packet'}]),'hello world','world hello'),
        ('Computer Networks','EASY','String Length','Read one line and print its length.',20,json.dumps([{'input':'abc','output':'3'},{'input':'network','output':'7'},{'input':'','output':'0'},{'input':'ip','output':'2'}]),'abc','3')
    ]
    c.executemany('INSERT INTO coding_questions (subject,difficulty,title,description,marks,test_cases,sample_input,sample_output) VALUES (?,?,?,?,?,?,?,?)', rows)
    db.commit(); db.close()

init_db(); seed_viva_if_empty(); normalize_questions_to_mcq(); seed_coding_if_empty()

def login_required(fn):
    @wraps(fn)
    def w(*a, **k):
        if 'user_id' not in session:
            flash('Please log in first.', 'warning')
            return redirect(url_for('login'))
        return fn(*a, **k)
    return w

def student_required(fn):
    @wraps(fn)
    @login_required
    def w(*a, **k):
        if session.get('role') != 'student':
            flash('Access Denied', 'danger')
            return redirect(url_for('login'))
        return fn(*a, **k)
    return w

def admin_required(fn):
    @wraps(fn)
    @login_required
    def w(*a, **k):
        if session.get('role') != 'admin':
            flash('Access Denied', 'danger')
            return redirect(url_for('login'))
        if session.get('admin_approval_status') != 'approved':
            flash('Admin access is not approved.', 'warning')
            return redirect(url_for('login'))
        return fn(*a, **k)
    return w

def main_admin_required(fn):
    @wraps(fn)
    @admin_required
    def w(*a, **k):
        if not session.get('is_main_admin') or not is_head_admin_email(session.get('email', '')):
            flash('Only main admin can access this page.', 'danger')
            return redirect(url_for('admin_dashboard'))
        return fn(*a, **k)
    return w

def role_home(role):
    return url_for('admin_dashboard') if role == 'admin' else url_for('student_dashboard')

def get_subjects():
    rows = get_db().execute('SELECT DISTINCT subject FROM coding_questions ORDER BY subject').fetchall()
    return [r['subject'] for r in rows] or SUBJECTS

def clear_exam_state():
    for k in ['exam_subject','exam_schedule_id','exam_seed','coding_question_ids','coding_question_index','coding_score','coding_breakdown','coding_feedback','pending_coding_result','coding_end_time','coding_submitted','submitted_coding_ids','plagiarism_detected','weak_areas','question_number','current_difficulty','total_viva_points','viva_feedback_list','asked_viva_ids','current_viva_question','current_viva_question_id','current_viva_keywords','current_viva_options','current_viva_correct_answer','proctoring_warning_count','proctoring_identity_failures','proctoring_terminated','proctoring_termination_reason','proctoring_recent_events','proctoring_no_face_since']:
        session.pop(k, None)

def parse_dt(dt_text):
    return datetime.strptime(dt_text, '%Y-%m-%d %H:%M')

def now_epoch():
    return int(datetime.now().timestamp())

def ensure_csrf_token():
    token = session.get('_csrf_token')
    if not token:
        token = secrets.token_urlsafe(32)
        session['_csrf_token'] = token
    return token

@app.context_processor
def inject_csrf_token():
    return {'csrf_token': ensure_csrf_token}

@app.before_request
def protect_against_csrf():
    if request.method != 'POST':
        return None
    if request.endpoint in CSRF_EXEMPT_ENDPOINTS:
        return None
    sent_token = (
        request.headers.get('X-CSRF-Token', '').strip()
        or request.form.get('_csrf_token', '').strip()
    )
    expected_token = session.get('_csrf_token', '').strip()
    if not expected_token or not sent_token or not secrets.compare_digest(sent_token, expected_token):
        wants_json = (
            request.headers.get('X-Requested-With', '').strip() == 'XMLHttpRequest'
            or 'application/json' in request.headers.get('Accept', '')
        )
        if wants_json:
            return jsonify({'ok': False, 'message': 'CSRF validation failed.'}), 400
        flash('Request validation failed. Please retry.', 'danger')
        return redirect(request.referrer or url_for('index'))
    return None

def schedule_runtime_status(schedule_row, now_dt):
    if schedule_row['status'] == 'completed':
        return 'Completed', False
    start_dt = parse_dt(schedule_row['start_time'])
    end_dt = parse_dt(schedule_row['end_time'])
    if now_dt < start_dt:
        return 'Upcoming', False
    if start_dt <= now_dt <= end_dt:
        return 'Live', True
    return 'Expired', False

def send_exam_reminder_email(recipient_email, username, subject, start_text, end_text, dashboard_link, start_link=None):
    gmail_user = os.getenv('GMAIL_USER', '').strip()
    gmail_app_password = os.getenv('GMAIL_APP_PASSWORD', '').strip()
    if not gmail_user or not gmail_app_password:
        raise RuntimeError('Gmail is not configured. Set GMAIL_USER and GMAIL_APP_PASSWORD.')

    msg = EmailMessage()
    msg['Subject'] = f'Upcoming exam reminder: {subject}'
    msg['From'] = gmail_user
    msg['To'] = recipient_email
    lines = [
        f"Hello {username or 'Student'},",
        '',
        f"Your {subject} exam starts at {start_text}.",
        f"The exam window ends at {end_text}.",
        '',
        f"Dashboard: {dashboard_link}",
    ]
    if start_link:
        lines.append(f"Start exam directly: {start_link}")
    lines.extend([
        '',
        'Open the link a few minutes early and keep your device ready.',
    ])
    msg.set_content('\n'.join(lines))
    with smtplib.SMTP_SSL('smtp.gmail.com', 465, timeout=20) as smtp:
        smtp.login(gmail_user, gmail_app_password)
        smtp.send_message(msg)

def maybe_send_schedule_reminders(student_id):
    now_dt = datetime.now()
    rows = get_db().execute(
        """
        SELECT es.id, es.subject, es.start_time, es.end_time, es.status, es.reminder_sent_at,
               u.username, u.email
        FROM exam_schedules es
        JOIN users u ON u.id = es.student_id
        WHERE es.student_id = ?
          AND es.status != 'completed'
          AND (es.reminder_sent_at IS NULL OR TRIM(es.reminder_sent_at) = '')
        ORDER BY es.start_time ASC
        """,
        (student_id,),
    ).fetchall()
    for row in rows:
        start_dt = parse_dt(row['start_time'])
        end_dt = parse_dt(row['end_time'])
        if now_dt > end_dt:
            continue
        seconds_to_start = int((start_dt - now_dt).total_seconds())
        if seconds_to_start > 5 * 60:
            continue
        dashboard_link = url_for('student_dashboard', _external=True)
        start_link = url_for('start_exam_link', schedule_id=row['id'], _external=True)
        send_exam_reminder_email(
            row['email'],
            row['username'],
            row['subject'],
            row['start_time'],
            row['end_time'],
            dashboard_link,
            start_link,
        )
        execute_write_with_retry(
            "UPDATE exam_schedules SET reminder_sent_at=? WHERE id=? AND student_id=?",
            (now_dt.strftime('%Y-%m-%d %H:%M:%S'), row['id'], student_id),
        )

def perf_label(total):
    if total >= 80: return 'Excellent'
    if total >= 60: return 'Good'
    if total >= 40: return 'Average'
    return 'Needs Improvement'

def next_diff(score10):
    if score10 >= 8: return 'HARD'
    if score10 >= 5: return 'MEDIUM'
    return 'EASY'

def parse_cases(raw):
    try: data = json.loads(raw or '[]')
    except json.JSONDecodeError: return []
    out = []
    for c in data:
        if isinstance(c, dict): out.append({'input': str(c.get('input','')), 'output': str(c.get('output','')).strip()})
    return out

def get_ast_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = get_ast_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ''

def validate_submitted_code(code):
    try:
        tree = ast.parse(code, mode='exec')
    except SyntaxError as ex:
        return False, f'syntax_error: {ex.msg}'
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name.split('.', 1)[0] for alias in node.names]
            else:
                names = [((node.module or '').split('.', 1)[0])]
            for name in names:
                if name in BLOCKED_CODE_IMPORTS:
                    return False, f'blocked_import: {name}'
        elif isinstance(node, ast.Call):
            call_name = get_ast_name(node.func).split('.', 1)[0]
            if call_name in BLOCKED_CODE_CALLS:
                return False, f'blocked_call: {call_name}'
    return True, ''

def run_code_case(code, inp):
    ok_to_run, reason = validate_submitted_code(code)
    if not ok_to_run:
        return False, reason
    temp_dir = None
    script_path = None
    try:
        temp_dir = tempfile.mkdtemp(prefix='exam_run_', dir=tempfile.gettempdir())
        script_path = os.path.join(temp_dir, 'submission.py')
        with open(script_path, 'w', encoding='utf-8') as f:
            f.write(code)
        run_env = {
            'PYTHONIOENCODING': 'utf-8',
            'PYTHONDONTWRITEBYTECODE': '1',
        }
        r = subprocess.run(
            [sys.executable, '-I', '-S', '-B', script_path],
            input=inp,
            text=True,
            capture_output=True,
            timeout=CODE_TIMEOUT_SECONDS,
            cwd=temp_dir,
            env=run_env,
        )
        if r.returncode != 0:
            err_text = (r.stderr or '').strip()
            return False, err_text if err_text else 'runtime_error'
        return True, (r.stdout or '').strip()
    except subprocess.TimeoutExpired:
        return False, 'timeout'
    except Exception:
        return False, 'execution_error'
    finally:
        if script_path and os.path.exists(script_path):
            try: os.remove(script_path)
            except OSError: pass
        if temp_dir and os.path.isdir(temp_dir):
            try:
                os.rmdir(temp_dir)
            except OSError:
                pass

def eval_code(code, cases, marks):
    """
    Evaluate student code against every test case and return transparent per-case results.

    score = (passed / total) * marks
    """
    if not cases:
        return 0, 0, 0, []
    passed = 0
    details = []
    for i, c in enumerate(cases, start=1):
        ok, out = run_code_case(code, c['input'])
        actual = out.strip() if ok else out
        expected = c['output'].strip()
        status = 'Passed' if ok and actual == expected else 'Failed'
        if status == 'Passed':
            passed += 1
        details.append(
            {
                'case': i,
                'status': status,
                'input': c['input'],
                'expected': expected,
                'actual': actual,
            }
        )
    total = len(cases)
    return round((passed / total) * marks), passed, total, details

def get_user_recommended_difficulty(user_id):
    """
    Difficulty selection based on student's previous total score:
    >=80 HARD, 50-79 MEDIUM, <50 EASY.
    """
    row = get_db().execute(
        "SELECT total_score FROM exam_results WHERE user_id=? ORDER BY id DESC LIMIT 1",
        (user_id,),
    ).fetchone()
    if not row:
        return 'MEDIUM'
    prev = int(row['total_score'])
    if prev >= 80:
        return 'HARD'
    if prev >= 50:
        return 'MEDIUM'
    return 'EASY'

def difficulty_fallback_order(preferred):
    preferred = (preferred or 'MEDIUM').upper()
    if preferred == 'HARD':
        return ['HARD', 'MEDIUM', 'EASY']
    if preferred == 'EASY':
        return ['EASY', 'MEDIUM', 'HARD']
    return ['MEDIUM', 'EASY', 'HARD']

def build_exam_seed(user_id, subject, attempt_date, attempt_key=''):
    seed_source = f"{user_id}|{subject}|{attempt_date}|{attempt_key}"
    return hashlib.sha256(seed_source.encode('utf-8')).hexdigest()[:16]

def pick_coding_question(db, subject, marks, preferred_difficulty, seed_value):
    """
    Seed-locked coding selection with deterministic fallback order.
    """
    rng = random.Random(f"{seed_value}|coding|{subject}|{marks}")
    for diff in difficulty_fallback_order(preferred_difficulty):
        rows = db.execute(
            'SELECT * FROM coding_questions WHERE subject=? AND difficulty=? AND marks=? ORDER BY id',
            (subject, diff, marks),
        ).fetchall()
        if rows:
            idx = rng.randrange(len(rows))
            return rows[idx], diff
    return None, None

def detect_plagiarism(question_id, submitted_code):
    """
    Basic plagiarism detection using difflib similarity against prior submissions.
    Flag if maximum similarity exceeds 70%.
    """
    rows = get_db().execute(
        "SELECT submitted_code FROM coding_submissions WHERE coding_question_id=?",
        (question_id,),
    ).fetchall()
    if not rows:
        return 0.0, 0
    max_ratio = 0.0
    for r in rows:
        old = r['submitted_code'] or ''
        ratio = difflib.SequenceMatcher(None, submitted_code, old).ratio() * 100.0
        if ratio > max_ratio:
            max_ratio = ratio
    return round(max_ratio, 2), 1 if max_ratio > 70.0 else 0

def select_viva_q(subject, difficulty, asked_ids, seed_value, question_number):
    q = "SELECT id,question,options,correct_answer FROM questions WHERE subject=? AND difficulty=? AND question_type='MCQ'"
    params = [subject, difficulty]
    if asked_ids:
        ph = ','.join(['?']*len(asked_ids))
        q += f' AND id NOT IN ({ph})'; params.extend(asked_ids)
    rows = get_db().execute(q, params).fetchall()
    if not rows:
        return None
    rng = random.Random(f"{seed_value}|viva|{subject}|{difficulty}|{question_number}")
    return rows[rng.randrange(len(rows))]

def eval_viva(selected_option, correct_answer):
    is_correct = selected_option.strip().lower() == correct_answer.strip().lower()
    if is_correct:
        return 9.0, 'Correct answer. Good conceptual clarity.', True
    return 3.0, 'Incorrect option. Revise fundamentals.', False

def build_weak_area_text(weak_areas):
    cleaned = [w.strip() for w in weak_areas if isinstance(w, str) and w.strip()]
    if not cleaned:
        return 'No major weak areas detected.'
    deduped = list(dict.fromkeys(cleaned))
    return '; '.join(deduped[:8])

def split_coding_breakdown(result_row):
    major = int(result_row['coding_major_score'] or 0)
    minor = int(result_row['coding_minor_score'] or 0)
    if major == 0 and minor == 0:
        # Backward compatibility for old results without per-part scores.
        total = int(result_row['coding_score'] or 0)
        major = min(50, total)
        minor = max(0, total - major)
    return major, minor

def generate_report_pdf(result_row):
    major_score, minor_score = split_coding_breakdown(result_row)
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    y = height - 50

    def draw_line(label, value):
        nonlocal y
        pdf.setFont('Helvetica-Bold', 11)
        pdf.drawString(50, y, f"{label}:")
        pdf.setFont('Helvetica', 11)
        pdf.drawString(210, y, str(value))
        y -= 22

    pdf.setFont('Helvetica-Bold', 18)
    pdf.drawString(50, y, 'Digital Lab Exam Report Card')
    y -= 35
    draw_line('Student Name', result_row['username'])
    draw_line('Subject', result_row['subject'])
    draw_line('Coding Score Breakdown', f"50-mark: {major_score}/50, 20-mark: {minor_score}/20")
    draw_line('Coding Total', f"{result_row['coding_score']}/70")
    draw_line('Viva Score', f"{result_row['viva_score']}/30")
    draw_line('Total Score', f"{result_row['total_score']}/100")
    performance_label = 'Disqualified' if (result_row['proctoring_status'] or '') == 'terminated' else perf_label(int(result_row['total_score'] or 0))
    draw_line('Performance Category', performance_label)
    draw_line('Plagiarism Flag', 'Yes' if int(result_row['plagiarism_flag'] or 0) == 1 else 'No')
    draw_line('Proctoring Status', (result_row['proctoring_status'] or 'clear').title())
    if result_row['termination_reason']:
        draw_line('Termination Reason', result_row['termination_reason'])
    draw_line('Warnings Recorded', int(result_row['warning_count'] or 0))
    draw_line('Weak Areas', result_row['weak_areas'] or 'No major weak areas detected.')
    draw_line('Date of Attempt', result_row['date'])
    draw_line('Seed Value', result_row['seed_value'] or 'N/A')
    pdf.setFont('Helvetica-Oblique', 9)
    pdf.drawString(50, 40, 'Generated by Digital Lab Exam System (offline).')
    pdf.showPage()
    pdf.save()
    buffer.seek(0)
    return buffer

def decode_image_data_url(image_data):
    if not FACE_AUTH_AVAILABLE:
        raise RuntimeError('Face authentication dependencies are not installed.')
    if not image_data:
        raise ValueError('Missing image payload.')
    if ',' not in image_data:
        raise ValueError('Invalid image payload format.')
    encoded = image_data.split(',', 1)[1]
    try:
        img_bytes = base64.b64decode(encoded)
    except Exception as ex:
        raise ValueError('Image payload decoding failed.') from ex
    np_buf = np.frombuffer(img_bytes, dtype=np.uint8)
    frame = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError('Image frame decode failed.')
    return frame

def extract_single_face_encoding(frame):
    if not FACE_AUTH_AVAILABLE:
        return None, 'face_auth_unavailable'
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    locations = face_recognition.face_locations(rgb)
    if len(locations) == 0:
        return None, 'no_face'
    if len(locations) > 1:
        return None, 'multiple_faces'
    encodings = face_recognition.face_encodings(rgb, known_face_locations=locations)
    if not encodings:
        return None, 'no_face'
    return encodings[0], None

def serialize_face_encoding(encoding):
    # Store NumPy embedding as SQLite BLOB for compact, lossless retrieval.
    return encoding.astype(np.float64).tobytes()

def deserialize_face_encoding(blob):
    if blob is None:
        return None
    return np.frombuffer(blob, dtype=np.float64)

def encode_face_encoding_for_session(encoding):
    blob = serialize_face_encoding(encoding)
    return base64.b64encode(blob).decode('ascii')

def decode_face_encoding_from_session(encoded_value):
    if not encoded_value:
        return None
    try:
        blob = base64.b64decode(encoded_value)
    except Exception:
        return None
    return deserialize_face_encoding(blob)

def get_face_error_message(code):
    if code == 'face_auth_unavailable':
        return 'Face authentication is unavailable. Install required libraries.'
    if code == 'no_face':
        return 'No face detected. Please center your face and try again.'
    if code == 'multiple_faces':
        return 'Multiple faces detected. Ensure only one face is visible.'
    if code == 'camera_failure':
        return 'Camera capture failed. Please allow camera access and retry.'
    return 'Face processing failed. Please try again.'

def has_main_admin():
    row = get_db().execute(
        "SELECT COUNT(*) AS c FROM users WHERE role='admin' AND is_main_admin=1"
    ).fetchone()
    return int(row['c'] or 0) > 0

def is_head_admin_email(email):
    return (email or '').strip().lower() == MAIN_ADMIN_EMAIL

def generate_otp_code():
    return ''.join(secrets.choice('0123456789') for _ in range(OTP_LENGTH))

def otp_hash(otp_code, context):
    seed = f"{otp_code}|{context}|{app.secret_key}"
    return hashlib.sha256(seed.encode('utf-8')).hexdigest()

def send_otp_email(recipient_email, otp_code, purpose_label):
    gmail_user = os.getenv('GMAIL_USER', '').strip()
    gmail_app_password = os.getenv('GMAIL_APP_PASSWORD', '').strip()
    if not gmail_user or not gmail_app_password:
        raise RuntimeError('Gmail OTP is not configured. Set GMAIL_USER and GMAIL_APP_PASSWORD.')

    msg = EmailMessage()
    msg['Subject'] = f'Your OTP for {purpose_label}'
    msg['From'] = gmail_user
    msg['To'] = recipient_email
    msg.set_content(
        f"Your One-Time Password (OTP) is: {otp_code}\n"
        f"This OTP is valid for {OTP_VALID_MINUTES} minutes.\n"
        "If you did not request this, ignore this email."
    )
    with smtplib.SMTP_SSL('smtp.gmail.com', 465, timeout=20) as smtp:
        smtp.login(gmail_user, gmail_app_password)
        smtp.send_message(msg)

def otp_is_expired(expires_ts):
    try:
        return now_epoch() > int(expires_ts)
    except Exception:
        return True

def set_user_session(user_row):
    session.clear()
    keys = set(user_row.keys()) if hasattr(user_row, 'keys') else set()
    session['user_id'] = user_row['id']
    session['username'] = user_row['username']
    session['email'] = user_row['email'] if 'email' in keys else ''
    session['role'] = user_row['role']
    session['is_main_admin'] = bool(user_row['is_main_admin']) if 'is_main_admin' in keys else False
    session['admin_approval_status'] = user_row['admin_approval_status'] if 'admin_approval_status' in keys else 'approved'

def get_user_face_encoding(user_id):
    row = get_db().execute('SELECT face_encoding FROM users WHERE id=?', (user_id,)).fetchone()
    if not row:
        return None
    return deserialize_face_encoding(row['face_encoding'])

def log_proctoring_event(user_id, schedule_id, subject, event_type, severity='info', page='', details=''):
    get_db().execute(
        """
        INSERT INTO proctoring_events
        (user_id, schedule_id, subject, page, event_type, severity, details, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id,
            schedule_id,
            subject,
            page or '',
            event_type,
            severity,
            details or '',
            datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        ),
    )
    get_db().commit()

def init_proctoring_state():
    session['proctoring_warning_count'] = 0
    session['proctoring_identity_failures'] = 0
    session['proctoring_terminated'] = False
    session.pop('proctoring_termination_reason', None)
    session['proctoring_recent_events'] = {}
    session.pop('proctoring_no_face_since', None)

def get_proctoring_warning_count():
    return int(session.get('proctoring_warning_count', 0) or 0)

def get_proctoring_status():
    return 'terminated' if session.get('proctoring_terminated') else 'clear'

def build_result_payload(result_id, subject, coding_score, viva_score, total_score, weak_area_text, plagiarism_flag, proctoring_status='clear', termination_reason=''):
    feedback = 'Exam terminated by proctoring system.' if proctoring_status == 'terminated' else 'Keep practicing.'
    performance = 'Disqualified' if proctoring_status == 'terminated' else perf_label(total_score)
    return {
        'id': result_id,
        'subject': subject,
        'coding_score': coding_score,
        'viva_score': viva_score,
        'total_score': total_score,
        'performance': performance,
        'feedback': feedback,
        'weak_areas': weak_area_text,
        'plagiarism_flag': plagiarism_flag,
        'proctoring_status': proctoring_status,
        'termination_reason': termination_reason,
        'warning_count': get_proctoring_warning_count(),
    }

def finalize_terminated_exam(reason):
    if session.get('proctoring_terminated'):
        return session.get('latest_result')
    subject = session.get('exam_subject')
    if not subject:
        return None
    session['proctoring_terminated'] = True
    session['proctoring_termination_reason'] = reason
    schedule_id = session.get('exam_schedule_id')
    user_id = session.get('user_id')
    coding_score = int(session.get('coding_score', 0) or 0)
    viva_score = 0
    total_score = coding_score
    plagiarism_flag = int(session.get('plagiarism_detected', 0) or 0)
    breakdown = dict(session.get('coding_breakdown', {'major_50': 0, 'minor_20': 0}))
    weak_areas = list(session.get('weak_areas', []))
    weak_areas.append(f'Proctoring termination: {reason}')
    weak_area_text = build_weak_area_text(weak_areas)
    cur = get_db().execute(
        """
        INSERT INTO exam_results
        (user_id,subject,coding_score,viva_score,total_score,plagiarism_flag,date,seed_value,coding_major_score,coding_minor_score,weak_areas,proctoring_status,termination_reason,warning_count)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        (
            user_id,
            subject,
            coding_score,
            viva_score,
            total_score,
            plagiarism_flag,
            datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            session.get('exam_seed'),
            int(breakdown.get('major_50', 0)),
            int(breakdown.get('minor_20', 0)),
            weak_area_text,
            'terminated',
            reason,
            get_proctoring_warning_count(),
        ),
    )
    result_id = cur.lastrowid
    if schedule_id:
        get_db().execute(
            "UPDATE exam_schedules SET status='terminated' WHERE id=? AND student_id=?",
            (schedule_id, user_id),
        )
    get_db().commit()
    session['latest_result'] = build_result_payload(
        result_id,
        subject,
        coding_score,
        viva_score,
        total_score,
        weak_area_text,
        plagiarism_flag,
        proctoring_status='terminated',
        termination_reason=reason,
    )
    clear_exam_state()
    return session.get('latest_result')

def find_user_by_face_encoding(probe_encoding):
    if not FACE_AUTH_AVAILABLE:
        return None
    rows = get_db().execute(
        """
        SELECT id, username, email, role, face_encoding, is_main_admin, admin_approval_status
        FROM users
        WHERE face_encoding IS NOT NULL
        """
    ).fetchall()
    if not rows:
        return None
    best_row = None
    best_distance = 10.0
    for row in rows:
        stored = deserialize_face_encoding(row['face_encoding'])
        if stored is None or stored.shape != probe_encoding.shape:
            continue
        # Lower face distance means higher similarity. Accept only within tolerance.
        distance = float(face_recognition.face_distance([stored], probe_encoding)[0])
        if distance < best_distance:
            best_distance = distance
            best_row = row
    if best_row is not None and best_distance <= FACE_MATCH_TOLERANCE:
        return best_row
    return None

@app.route('/')
def index():
    if session.get('user_id'): return redirect(role_home(session.get('role','student')))
    return render_template('index.html')

@app.route('/register', methods=['GET','POST'])
def register():
    if request.method == 'POST':
        action = request.form.get('action', 'request_otp').strip().lower()
        if action == 'resend_otp':
            pending = session.get('register_pending')
            if not pending:
                flash('Registration session expired. Please restart registration.', 'warning')
                return render_template('register.html')
            email = pending.get('email', '').strip().lower()
            otp_code = generate_otp_code()
            try:
                send_otp_email(email, otp_code, 'Registration')
            except Exception as ex:
                flash(str(ex), 'danger')
                return render_template(
                    'register.html',
                    otp_stage=True,
                    pending_username=pending.get('username', ''),
                    pending_email=email,
                    pending_role=pending.get('role', 'student'),
                )
            session['register_otp_hash'] = otp_hash(otp_code, f"register:{email}")
            session['register_otp_expires'] = now_epoch() + OTP_VALID_MINUTES * 60
            flash('OTP resent to your Gmail.', 'info')
            return render_template(
                'register.html',
                otp_stage=True,
                pending_username=pending.get('username', ''),
                pending_email=email,
                pending_role=pending.get('role', 'student'),
            )

        if action == 'request_otp':
            username = request.form.get('username', '').strip()
            email = request.form.get('email', '').strip().lower()
            password = request.form.get('password', '')
            role = request.form.get('role', 'student').strip().lower()
            if not username or not email or not password:
                flash('All fields are required.', 'danger')
                return render_template('register.html')
            if role not in ROLES:
                flash('Invalid role selected.', 'danger')
                return render_template('register.html')
            if get_db().execute('SELECT id FROM users WHERE email=?', (email,)).fetchone():
                flash('Email already registered.', 'danger')
                return render_template('register.html')
            otp_code = generate_otp_code()
            try:
                send_otp_email(email, otp_code, 'Registration')
            except Exception as ex:
                flash(str(ex), 'danger')
                return render_template('register.html')
            session['register_pending'] = {
                'username': username,
                'email': email,
                'password_hash': generate_password_hash(password),
                'role': role,
            }
            session['register_otp_hash'] = otp_hash(otp_code, f"register:{email}")
            session['register_otp_expires'] = now_epoch() + OTP_VALID_MINUTES * 60
            flash('OTP sent to your Gmail. Enter OTP to complete registration.', 'info')
            return render_template(
                'register.html',
                otp_stage=True,
                pending_username=username,
                pending_email=email,
                pending_role=role,
            )

        if action == 'verify_otp':
            entered_otp = request.form.get('otp_code', '').strip()
            pending = session.get('register_pending')
            expected_otp_hash = session.get('register_otp_hash', '')
            expires_ts = session.get('register_otp_expires')
            if not pending:
                flash('Registration session expired. Please restart registration.', 'warning')
                return render_template('register.html')
            if otp_is_expired(expires_ts):
                session.pop('register_pending', None)
                session.pop('register_otp_hash', None)
                session.pop('register_otp_expires', None)
                flash('OTP expired. Please request a new OTP.', 'warning')
                return render_template('register.html')
            email_ctx = pending.get('email', '').strip().lower()
            if otp_hash(entered_otp, f"register:{email_ctx}") != expected_otp_hash:
                flash('Invalid OTP.', 'danger')
                return render_template(
                    'register.html',
                    otp_stage=True,
                    pending_username=pending.get('username', ''),
                    pending_email=pending.get('email', ''),
                    pending_role=pending.get('role', 'student'),
                )

            try:
                role = pending.get('role', 'student')
                is_main_admin = 0
                approval_status = 'approved'
                if role == 'admin':
                    pending_email = pending.get('email', '').strip().lower()
                    if is_head_admin_email(pending_email):
                        is_main_admin = 1
                        approval_status = 'approved'
                    else:
                        approval_status = 'pending'
                execute_write_with_retry(
                    """
                    INSERT INTO users (username,email,password_hash,role,is_main_admin,admin_approval_status)
                    VALUES (?,?,?,?,?,?)
                    """,
                    (
                        pending.get('username', '').strip(),
                        pending.get('email', '').strip().lower(),
                        pending.get('password_hash', ''),
                        role,
                        is_main_admin,
                        approval_status,
                    ),
                )
                session.pop('register_pending', None)
                session.pop('register_otp_hash', None)
                session.pop('register_otp_expires', None)
                if role == 'admin' and is_main_admin == 1:
                    flash('Main admin account created successfully. Please log in.', 'success')
                elif role == 'admin':
                    flash('Admin registration request submitted. Wait for main admin approval.', 'info')
                else:
                    flash('Registration successful. Please log in.', 'success')
                return redirect(url_for('login'))
            except sqlite3.IntegrityError:
                flash('Email already registered.', 'danger')
            except sqlite3.OperationalError as ex:
                if is_db_busy_error(ex):
                    flash('Database is busy. Please try again.', 'warning')
                else:
                    flash(f'Database error: {ex}', 'danger')
            return render_template('register.html')

    return render_template('register.html')

@app.route('/face_register', methods=['GET', 'POST'])
def face_register():
    if not FACE_AUTH_AVAILABLE:
        flash('Face authentication libraries are not installed on this server.', 'danger')
        return redirect(url_for('register'))
    if request.method == 'POST':
        action = request.form.get('action', 'request_otp').strip().lower()
        if action == 'resend_otp':
            pending = session.get('face_register_pending')
            if not pending:
                flash('Registration session expired. Please restart face registration.', 'warning')
                return render_template('face_register.html')
            email = pending.get('email', '').strip().lower()
            otp_code = generate_otp_code()
            try:
                send_otp_email(email, otp_code, 'Face Registration')
            except Exception as ex:
                flash(str(ex), 'danger')
                return render_template(
                    'face_register.html',
                    otp_stage=True,
                    pending_username=pending.get('username', ''),
                    pending_email=email,
                    pending_role=pending.get('role', 'student'),
                )
            session['face_register_otp_hash'] = otp_hash(otp_code, f"face_register:{email}")
            session['face_register_otp_expires'] = now_epoch() + OTP_VALID_MINUTES * 60
            flash('OTP resent to your Gmail.', 'info')
            return render_template(
                'face_register.html',
                otp_stage=True,
                pending_username=pending.get('username', ''),
                pending_email=email,
                pending_role=pending.get('role', 'student'),
            )

        if action == 'request_otp':
            username = request.form.get('username', '').strip()
            email = request.form.get('email', '').strip().lower()
            password = request.form.get('password', '')
            role = request.form.get('role', 'student').strip().lower()
            image_data = request.form.get('image_data', '').strip()
            capture_error = request.form.get('capture_error', '').strip()

            if capture_error:
                flash(get_face_error_message('camera_failure'), 'danger')
                return render_template('face_register.html', pending_username=username, pending_email=email, pending_role=role)
            if not username or not email or not password:
                flash('All fields are required.', 'danger')
                return render_template('face_register.html', pending_username=username, pending_email=email, pending_role=role)
            if role not in ROLES:
                flash('Invalid role selected.', 'danger')
                return render_template('face_register.html', pending_username=username, pending_email=email, pending_role=role)
            if get_db().execute('SELECT id FROM users WHERE email=?', (email,)).fetchone():
                flash('Email already registered.', 'danger')
                return render_template('face_register.html', pending_username=username, pending_email=email, pending_role=role)
            if not image_data:
                flash('Face image is required.', 'danger')
                return render_template('face_register.html', pending_username=username, pending_email=email, pending_role=role)

            try:
                frame = decode_image_data_url(image_data)
                face_encoding, err_code = extract_single_face_encoding(frame)
                if err_code:
                    flash(get_face_error_message(err_code), 'danger')
                    return render_template('face_register.html', pending_username=username, pending_email=email, pending_role=role)
                otp_code = generate_otp_code()
                send_otp_email(email, otp_code, 'Face Registration')
            except ValueError as ex:
                flash(str(ex), 'danger')
                return render_template('face_register.html', pending_username=username, pending_email=email, pending_role=role)
            except RuntimeError as ex:
                flash(str(ex), 'danger')
                return render_template('face_register.html', pending_username=username, pending_email=email, pending_role=role)
            except Exception:
                flash('Face registration failed. Please try again.', 'danger')
                return render_template('face_register.html', pending_username=username, pending_email=email, pending_role=role)

            session['face_register_pending'] = {
                'username': username,
                'email': email,
                'password_hash': generate_password_hash(password),
                'role': role,
                'face_encoding': encode_face_encoding_for_session(face_encoding),
            }
            session['face_register_otp_hash'] = otp_hash(otp_code, f"face_register:{email}")
            session['face_register_otp_expires'] = now_epoch() + OTP_VALID_MINUTES * 60
            flash('OTP sent to your Gmail. Enter OTP to complete face registration.', 'info')
            return render_template(
                'face_register.html',
                otp_stage=True,
                pending_username=username,
                pending_email=email,
                pending_role=role,
            )

        if action == 'verify_otp':
            entered_otp = request.form.get('otp_code', '').strip()
            pending = session.get('face_register_pending')
            expected_otp_hash = session.get('face_register_otp_hash', '')
            expires_ts = session.get('face_register_otp_expires')
            if not pending:
                flash('Registration session expired. Please restart face registration.', 'warning')
                return render_template('face_register.html')
            if otp_is_expired(expires_ts):
                session.pop('face_register_pending', None)
                session.pop('face_register_otp_hash', None)
                session.pop('face_register_otp_expires', None)
                flash('OTP expired. Please request a new OTP.', 'warning')
                return render_template('face_register.html')
            email_ctx = pending.get('email', '').strip().lower()
            if otp_hash(entered_otp, f"face_register:{email_ctx}") != expected_otp_hash:
                flash('Invalid OTP.', 'danger')
                return render_template(
                    'face_register.html',
                    otp_stage=True,
                    pending_username=pending.get('username', ''),
                    pending_email=pending.get('email', ''),
                    pending_role=pending.get('role', 'student'),
                )
            face_encoding = decode_face_encoding_from_session(pending.get('face_encoding', ''))
            if face_encoding is None:
                session.pop('face_register_pending', None)
                session.pop('face_register_otp_hash', None)
                session.pop('face_register_otp_expires', None)
                flash('Face registration session expired. Please try again.', 'warning')
                return render_template('face_register.html')

            try:
                role = pending.get('role', 'student')
                is_main_admin = 0
                approval_status = 'approved'
                if role == 'admin':
                    pending_email = pending.get('email', '').strip().lower()
                    if is_head_admin_email(pending_email):
                        is_main_admin = 1
                        approval_status = 'approved'
                    else:
                        approval_status = 'pending'
                user_id = execute_write_with_retry(
                    """
                    INSERT INTO users (username,email,password_hash,role,is_main_admin,admin_approval_status)
                    VALUES (?,?,?,?,?,?)
                    """,
                    (
                        pending.get('username', '').strip(),
                        pending.get('email', '').strip().lower(),
                        pending.get('password_hash', ''),
                        role,
                        is_main_admin,
                        approval_status,
                    ),
                )
                encoded_face = serialize_face_encoding(face_encoding)
                execute_write_with_retry(
                    'UPDATE users SET face_encoding=? WHERE id=?',
                    (encoded_face, user_id),
                )
                execute_write_with_retry(
                    'INSERT INTO user_faces (user_id, face_encoding, created_at) VALUES (?,?,?)',
                    (user_id, encoded_face, datetime.now().strftime('%Y-%m-%d %H:%M:%S')),
                )
                session.pop('face_register_pending', None)
                session.pop('face_register_otp_hash', None)
                session.pop('face_register_otp_expires', None)
                if role == 'admin' and is_main_admin == 1:
                    flash('Main admin face registration successful. Please log in.', 'success')
                elif role == 'admin':
                    flash('Admin face registration request submitted. Wait for main admin approval.', 'info')
                else:
                    flash('Face registration successful. Please log in.', 'success')
                return redirect(url_for('login'))
            except sqlite3.IntegrityError:
                flash('Email already registered.', 'danger')
            except sqlite3.OperationalError as ex:
                if is_db_busy_error(ex):
                    flash('Database is busy. Please try again.', 'warning')
                else:
                    flash(f'Database error: {ex}', 'danger')
            return render_template(
                'face_register.html',
                otp_stage=True,
                pending_username=pending.get('username', ''),
                pending_email=pending.get('email', ''),
                pending_role=pending.get('role', 'student'),
            )
    return render_template('face_register.html')

@app.route('/login', methods=['GET','POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        u = get_db().execute(
            'SELECT id, username, email, password_hash, role, is_main_admin, admin_approval_status FROM users WHERE email=?',
            (email,),
        ).fetchone()
        if not (u and check_password_hash(u['password_hash'], password)):
            flash('Invalid email or password.', 'danger')
            return render_template('login.html')
        if u['role'] == 'admin' and (u['admin_approval_status'] or 'approved') != 'approved':
            status = (u['admin_approval_status'] or 'pending').strip().lower()
            if status == 'rejected':
                flash('Your admin request was rejected by main admin.', 'danger')
            else:
                flash('Your admin request is pending main admin approval.', 'warning')
            return render_template('login.html')
        set_user_session(u)
        return redirect(role_home(u['role']))

    return render_template('login.html')

@app.route('/face_login', methods=['GET'])
def face_login():
    if not FACE_AUTH_AVAILABLE:
        flash('Face authentication libraries are not installed on this server.', 'danger')
        return redirect(url_for('login'))
    return render_template('face_login.html')

@app.route('/face_login_check', methods=['POST'])
def face_login_check():
    if not FACE_AUTH_AVAILABLE:
        return jsonify({'ok': False, 'message': get_face_error_message('face_auth_unavailable')}), 503
    image_data = request.form.get('image_data', '').strip()
    capture_error = request.form.get('capture_error', '').strip()
    if capture_error:
        return jsonify({'ok': False, 'message': get_face_error_message('camera_failure')})
    if not image_data:
        return jsonify({'ok': False, 'message': 'Waiting for camera frame...'})
    try:
        frame = decode_image_data_url(image_data)
        face_encoding, err_code = extract_single_face_encoding(frame)
        if err_code:
            return jsonify({'ok': False, 'message': get_face_error_message(err_code)})
        matched_user = find_user_by_face_encoding(face_encoding)
        if not matched_user:
            return jsonify({'ok': False, 'message': 'Biometric authentication failed'})
        if matched_user['role'] == 'admin' and (matched_user['admin_approval_status'] or 'approved') != 'approved':
            return jsonify({'ok': False, 'message': 'Admin account is pending/rejected by main admin'})
        set_user_session(matched_user)
        return jsonify({'ok': True, 'redirect': role_home(matched_user['role'])})
    except Exception:
        return jsonify({'ok': False, 'message': 'Biometric authentication failed'})

@app.route('/exam_monitor', methods=['POST'])
@student_required
def exam_monitor():
    if 'exam_subject' not in session:
        return jsonify({'ok': False, 'message': 'No active exam session.'}), 400
    if session.get('proctoring_terminated'):
        return jsonify({
            'ok': False,
            'terminated': True,
            'redirect': url_for('result'),
            'reason': session.get('proctoring_termination_reason', 'Exam terminated.'),
        })

    page = request.form.get('page', '').strip() or 'unknown'
    event_type = request.form.get('event_type', '').strip() or 'heartbeat'
    details = request.form.get('details', '').strip()
    image_data = request.form.get('image_data', '').strip()
    schedule_id = session.get('exam_schedule_id')
    subject = session.get('exam_subject', '')
    user_id = session['user_id']

    recent = dict(session.get('proctoring_recent_events', {}))
    now_ts = now_epoch()
    last_ts = int(recent.get(event_type, 0) or 0)
    if event_type != 'heartbeat' and now_ts - last_ts >= PROCTORING_EVENT_COOLDOWN_SECONDS:
        recent[event_type] = now_ts
        session['proctoring_recent_events'] = recent
        log_proctoring_event(user_id, schedule_id, subject, event_type, 'warning', page, details)
        session['proctoring_warning_count'] = get_proctoring_warning_count() + 1

    identity_message = 'Waiting for identity check...'
    identity_ok = False
    if image_data:
        try:
            frame = decode_image_data_url(image_data)
            face_encoding, err_code = extract_single_face_encoding(frame)
            if err_code:
                if err_code == 'no_face':
                    first_seen = int(session.get('proctoring_no_face_since', 0) or 0)
                    if not first_seen:
                        session['proctoring_no_face_since'] = now_ts
                        identity_message = f'No face detected. Return to the camera within {FACE_ABSENCE_GRACE_SECONDS} seconds.'
                    elif now_ts - first_seen >= FACE_ABSENCE_GRACE_SECONDS:
                        session['proctoring_identity_failures'] = int(session.get('proctoring_identity_failures', 0) or 0) + 1
                        session.pop('proctoring_no_face_since', None)
                        identity_message = get_face_error_message(err_code)
                        log_proctoring_event(user_id, schedule_id, subject, 'identity_warning', 'warning', page, identity_message)
                    else:
                        remaining = FACE_ABSENCE_GRACE_SECONDS - (now_ts - first_seen)
                        identity_message = f'No face detected. Return to the camera within {max(1, remaining)} seconds.'
                else:
                    session.pop('proctoring_no_face_since', None)
                    session['proctoring_identity_failures'] = int(session.get('proctoring_identity_failures', 0) or 0) + 1
                    identity_message = get_face_error_message(err_code)
                    log_proctoring_event(user_id, schedule_id, subject, 'identity_warning', 'warning', page, identity_message)
            else:
                session.pop('proctoring_no_face_since', None)
                stored = get_user_face_encoding(user_id)
                if stored is None or stored.shape != face_encoding.shape:
                    session['proctoring_identity_failures'] = int(session.get('proctoring_identity_failures', 0) or 0) + 1
                    identity_message = 'Registered face template is missing or invalid.'
                    log_proctoring_event(user_id, schedule_id, subject, 'identity_warning', 'warning', page, identity_message)
                else:
                    distance = float(face_recognition.face_distance([stored], face_encoding)[0])
                    if distance > FACE_MATCH_TOLERANCE:
                        session['proctoring_identity_failures'] = int(session.get('proctoring_identity_failures', 0) or 0) + 1
                        identity_message = f'Face mismatch detected (distance {distance:.3f}).'
                        log_proctoring_event(user_id, schedule_id, subject, 'identity_mismatch', 'danger', page, identity_message)
                    else:
                        session['proctoring_identity_failures'] = 0
                        identity_ok = True
                        identity_message = f'Face accepted (match {max(0.0, 1.0 - distance):.2f}).'
        except Exception:
            session.pop('proctoring_no_face_since', None)
            session['proctoring_identity_failures'] = int(session.get('proctoring_identity_failures', 0) or 0) + 1
            identity_message = 'Identity verification failed.'
            log_proctoring_event(user_id, schedule_id, subject, 'identity_warning', 'warning', page, identity_message)

    if int(session.get('proctoring_identity_failures', 0) or 0) >= MAX_IDENTITY_FAILURES:
        reason = 'Identity verification failed repeatedly. Exam terminated.'
        log_proctoring_event(user_id, schedule_id, subject, 'exam_terminated', 'danger', page, reason)
        finalize_terminated_exam(reason)
        return jsonify({'ok': False, 'terminated': True, 'redirect': url_for('result'), 'reason': reason})

    if get_proctoring_warning_count() >= MAX_PROCTORING_WARNINGS:
        reason = 'Repeated exam rule violations detected. Exam terminated.'
        log_proctoring_event(user_id, schedule_id, subject, 'exam_terminated', 'danger', page, reason)
        finalize_terminated_exam(reason)
        return jsonify({'ok': False, 'terminated': True, 'redirect': url_for('result'), 'reason': reason})

    return jsonify({
        'ok': True,
        'warning_count': get_proctoring_warning_count(),
        'warning_limit': MAX_PROCTORING_WARNINGS,
        'identity_failures': int(session.get('proctoring_identity_failures', 0) or 0),
        'identity_limit': MAX_IDENTITY_FAILURES,
        'identity_message': identity_message,
        'identity_ok': identity_ok,
    })

@app.route('/logout', methods=['POST'])
def logout():
    session.clear(); flash('You have been logged out.', 'info'); return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard_redirect():
    return redirect(role_home(session.get('role','student')))

@app.route('/student_dashboard')
@student_required
def student_dashboard():
    try:
        maybe_send_schedule_reminders(session['user_id'])
    except Exception:
        pass
    db = get_db()
    rows = db.execute('SELECT id,subject,coding_score,viva_score,total_score,date FROM exam_results WHERE user_id=? ORDER BY id DESC', (session['user_id'],)).fetchall()
    avg = db.execute('SELECT AVG(total_score) avg_total FROM exam_results WHERE user_id=?', (session['user_id'],)).fetchone()['avg_total']
    overall = round(float(avg),2) if avg else None
    latest = rows[0] if rows else None
    score_compare = {
        'coding': int(latest['coding_score']) if latest else 0,
        'viva': int(latest['viva_score']) if latest else 0,
    }
    recent_rows = list(rows[:30])
    history_rows = list(reversed(recent_rows))
    history_labels = [f"Attempt {i + 1}" for i in range(len(history_rows))]
    history_scores = [int(r['total_score']) for r in history_rows]
    schedule_rows = db.execute(
        """
        SELECT id, subject, start_time, end_time, status
        FROM exam_schedules
        WHERE student_id = ?
        ORDER BY id DESC
        """,
        (session['user_id'],),
    ).fetchall()
    now_dt = datetime.now()
    schedules = []
    for s in schedule_rows:
        label, can_start = schedule_runtime_status(s, now_dt)
        schedules.append(
            {
                'id': s['id'],
                'subject': s['subject'],
                'start_time': s['start_time'],
                'end_time': s['end_time'],
                'status': s['status'],
                'runtime_label': label,
                'can_start': can_start,
            }
        )
    return render_template(
        'student_dashboard.html',
        results=rows,
        overall_avg=overall,
        schedules=schedules,
        current_time=now_dt.strftime('%Y-%m-%d %H:%M'),
        score_compare=score_compare,
        history_labels=history_labels,
        history_scores=history_scores,
    )

@app.route('/student_dashboard/heartbeat', methods=['POST'])
@student_required
def student_dashboard_heartbeat():
    try:
        maybe_send_schedule_reminders(session['user_id'])
    except Exception:
        return jsonify({'ok': False}), 500
    return jsonify({'ok': True})

def begin_scheduled_exam(schedule_id):
    schedule = get_db().execute(
        """
        SELECT id, subject, start_time, end_time, status
        FROM exam_schedules
        WHERE id = ? AND student_id = ?
        """,
        (schedule_id, session['user_id']),
    ).fetchone()
    if not schedule:
        flash('Scheduled exam not found.', 'danger')
        return redirect(url_for('student_dashboard'))

    runtime_label, can_start = schedule_runtime_status(schedule, datetime.now())
    if not can_start:
        flash(f'You cannot start this exam now. Current state: {runtime_label}.', 'warning')
        return redirect(url_for('student_dashboard'))
    if not FACE_AUTH_AVAILABLE:
        flash('Exam proctoring requires face authentication libraries on the server.', 'danger')
        return redirect(url_for('student_dashboard'))
    if get_user_face_encoding(session['user_id']) is None:
        flash('Face registration is required before starting the exam.', 'warning')
        return redirect(url_for('face_register'))

    subject = schedule['subject']
    recommended_difficulty = get_user_recommended_difficulty(session['user_id'])
    attempt_date = datetime.now().strftime('%Y-%m-%d')
    seed_value = build_exam_seed(session['user_id'], subject, attempt_date, str(schedule_id))
    db = get_db()
    major, major_diff = pick_coding_question(db, subject, MAJOR_MARKS, recommended_difficulty, seed_value)
    minor, minor_diff = pick_coding_question(db, subject, MINOR_MARKS, recommended_difficulty, seed_value)
    if not major or not minor:
        flash(f'Admin must configure both 50 and 20 mark coding questions for {subject}.', 'warning')
        return redirect(url_for('student_dashboard'))
    if major_diff != recommended_difficulty or minor_diff != recommended_difficulty:
        flash(
            f'Adaptive target was {recommended_difficulty}. Started with available set: Major {major_diff}, Minor {minor_diff}.',
            'info',
        )
    clear_exam_state()
    session['exam_subject'] = subject
    session['exam_schedule_id'] = schedule_id
    session['exam_seed'] = seed_value
    session['coding_question_ids'] = [major['id'], minor['id']]
    session['coding_question_index'] = 0
    session['coding_score'] = 0
    session['coding_breakdown'] = {'major_50': 0, 'minor_20': 0}
    session['coding_feedback'] = []
    session['submitted_coding_ids'] = []
    session['coding_submitted'] = False
    session['plagiarism_detected'] = 0
    session['weak_areas'] = []
    session['coding_end_time'] = int((datetime.now() + timedelta(seconds=CODING_EXAM_DURATION_SECONDS)).timestamp())
    init_proctoring_state()
    log_proctoring_event(session['user_id'], schedule_id, subject, 'exam_started', 'info', 'coding', 'Scheduled exam started.')
    return redirect(url_for('coding_exam'))

@app.route('/start_exam', methods=['POST'])
@student_required
def start_exam():
    schedule_id_raw = request.form.get('schedule_id', '').strip()
    if not schedule_id_raw.isdigit():
        flash('Please choose a valid scheduled exam.', 'danger'); return redirect(url_for('student_dashboard'))
    schedule_id = int(schedule_id_raw)
    return begin_scheduled_exam(schedule_id)

@app.route('/start_exam_link/<int:schedule_id>')
@student_required
def start_exam_link(schedule_id):
    return begin_scheduled_exam(schedule_id)

@app.route('/coding_exam', methods=['GET','POST'])
@student_required
def coding_exam():
    if 'coding_question_ids' not in session or 'coding_question_index' not in session:
        flash('Start your exam from student dashboard.', 'warning'); return redirect(url_for('student_dashboard'))
    if session.get('proctoring_terminated'):
        return redirect(url_for('result'))
    if session.get('coding_submitted'):
        flash('Exam already submitted.', 'info')
        return redirect(url_for('start_viva_after_coding'))

    q_ids = list(session.get('coding_question_ids', [])); idx = int(session.get('coding_question_index', 0))
    if idx >= len(q_ids): return redirect(url_for('start_viva_after_coding'))
    end_time = int(session.get('coding_end_time', 0))
    remaining_seconds = max(0, end_time - now_epoch())
    if end_time and remaining_seconds == 0:
        session['coding_submitted'] = True
        session['coding_question_index'] = len(q_ids)
        session.pop('pending_coding_result', None)
        flash('Time Up. Coding section auto-submitted.', 'warning')
        return redirect(url_for('start_viva_after_coding'))

    qrow = get_db().execute('SELECT * FROM coding_questions WHERE id=?', (q_ids[idx],)).fetchone()
    if qrow is None:
        flash('Coding question not found.', 'danger'); return redirect(url_for('student_dashboard'))
    cases = parse_cases(qrow['test_cases'])
    visible_cases = cases[:2]
    sample_input = qrow['sample_input'] if qrow['sample_input'] else (visible_cases[0]['input'] if visible_cases else '')
    sample_output = qrow['sample_output'] if qrow['sample_output'] else (visible_cases[0]['output'] if visible_cases else '')
    pending = session.get('pending_coding_result')

    if request.method == 'POST':
        action = request.form.get('action', 'submit')
        if action == 'timeout':
            session['coding_submitted'] = True
            session['coding_question_index'] = len(q_ids)
            session.pop('pending_coding_result', None)
            flash('Time Up. Coding section auto-submitted.', 'warning')
            return redirect(url_for('start_viva_after_coding'))

        # Continue to next program only after current evaluated result is acknowledged.
        if action == 'continue':
            if not pending or pending.get('question_id') != qrow['id']:
                flash('Submit this program first.', 'warning')
                return render_template(
                    'coding_exam.html',
                    question=qrow,
                    question_number=idx + 1,
                    total_questions=len(q_ids),
                    sample_input=sample_input,
                    sample_output=sample_output,
                    visible_cases=visible_cases,
                    code_text='',
                    evaluation=None,
                    question_locked=False,
                    exam_end_time=end_time,
                    remaining_seconds=remaining_seconds,
                )

            score = int(pending['score'])
            passed = int(pending['passed'])
            total = int(pending['total'])

            session['coding_score'] = int(session.get('coding_score', 0)) + score
            breakdown = dict(session.get('coding_breakdown', {'major_50': 0, 'minor_20': 0}))
            if int(qrow['marks']) == MAJOR_MARKS:
                breakdown['major_50'] = int(breakdown.get('major_50', 0)) + score
            elif int(qrow['marks']) == MINOR_MARKS:
                breakdown['minor_20'] = int(breakdown.get('minor_20', 0)) + score
            session['coding_breakdown'] = breakdown
            fb = list(session.get('coding_feedback', []))
            fb.append(f"{qrow['title']}: passed {passed}/{total} test cases, score {score}/{qrow['marks']}")
            session['coding_feedback'] = fb
            if passed < total:
                weak = list(session.get('weak_areas', []))
                weak.append(f"Coding: {qrow['title']} ({passed}/{total} cases passed)")
                session['weak_areas'] = weak

            session.pop('pending_coding_result', None)
            session['coding_question_index'] = idx + 1
            if session['coding_question_index'] >= len(q_ids):
                session['coding_submitted'] = True
                flash('Coding exam completed. Starting viva section.', 'success')
                return redirect(url_for('start_viva_after_coding'))
            return redirect(url_for('coding_exam'))

        code = request.form.get('code', '')
        if not code.strip():
            flash('Please write code before submitting.', 'danger')
            return render_template(
                'coding_exam.html',
                question=qrow,
                question_number=idx + 1,
                total_questions=len(q_ids),
                sample_input=sample_input,
                sample_output=sample_output,
                visible_cases=visible_cases,
                code_text='',
                evaluation=None,
                question_locked=False,
                exam_end_time=end_time,
                remaining_seconds=remaining_seconds,
            )

        submitted_ids = list(session.get('submitted_coding_ids', []))
        if qrow['id'] in submitted_ids or (pending and pending.get('question_id') == qrow['id']):
            flash('This program is already evaluated. Click Continue to proceed.', 'warning')
            return render_template(
                'coding_exam.html',
                question=qrow,
                question_number=idx + 1,
                total_questions=len(q_ids),
                sample_input=sample_input,
                sample_output=sample_output,
                visible_cases=visible_cases,
                code_text='',
                evaluation=pending.get('evaluation'),
                question_locked=True,
                exam_end_time=end_time,
                remaining_seconds=remaining_seconds,
            )

        score, passed, total, details = eval_code(code, cases, int(qrow['marks']))
        similarity_percent, plagiarism_flag = detect_plagiarism(qrow['id'], code)
        session['plagiarism_detected'] = max(int(session.get('plagiarism_detected', 0)), int(plagiarism_flag))
        evaluation = {
            'score': int(score),
            'passed': int(passed),
            'total': int(total),
            'details': details,
            'similarity_percent': similarity_percent,
            'plagiarism_flag': plagiarism_flag,
        }
        # Persist attempted code with per-test-case results for admin review.
        get_db().execute(
            """
            INSERT INTO coding_submissions
            (user_id, subject, coding_question_id, question_title, marks, passed_cases, total_cases, obtained_score, submitted_code, case_results, similarity_percent, plagiarism_flag, date)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session['user_id'],
                session.get('exam_subject', ''),
                qrow['id'],
                qrow['title'],
                int(qrow['marks']),
                int(passed),
                int(total),
                int(score),
                code,
                json.dumps(details),
                float(similarity_percent),
                int(plagiarism_flag),
                datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            ),
        )
        get_db().commit()
        submitted_ids = list(session.get('submitted_coding_ids', []))
        if qrow['id'] not in submitted_ids:
            submitted_ids.append(qrow['id'])
        session['submitted_coding_ids'] = submitted_ids

        # Keep only compact metadata in session; do not store full code in cookie-backed session.
        session['pending_coding_result'] = {
            'question_id': qrow['id'],
            'score': int(score),
            'passed': int(passed),
            'total': int(total),
            'evaluation': evaluation,
        }
        # Keep student on same page and show transparent case-wise results.
        return render_template(
            'coding_exam.html',
            question=qrow,
            question_number=idx + 1,
            total_questions=len(q_ids),
            sample_input=sample_input,
            sample_output=sample_output,
            visible_cases=visible_cases,
            code_text=code,
            evaluation=evaluation,
            question_locked=True,
            exam_end_time=end_time,
            remaining_seconds=remaining_seconds,
        )

    # GET view: show existing pending result if user already submitted current question.
    evaluation = None
    code_text = ''
    question_locked = False
    if pending and pending.get('question_id') == qrow['id']:
        evaluation = pending.get('evaluation')
        question_locked = True
    if qrow['id'] in list(session.get('submitted_coding_ids', [])):
        question_locked = True

    return render_template(
        'coding_exam.html',
        question=qrow,
        question_number=idx + 1,
        total_questions=len(q_ids),
        sample_input=sample_input,
        sample_output=sample_output,
        visible_cases=visible_cases,
        code_text=code_text,
        evaluation=evaluation,
        question_locked=question_locked,
        exam_end_time=end_time,
        remaining_seconds=remaining_seconds,
    )

@app.route('/start_viva')
@student_required
def start_viva_after_coding():
    if 'coding_score' not in session or 'exam_subject' not in session:
        flash('Complete coding exam first.', 'warning'); return redirect(url_for('student_dashboard'))
    if 'exam_seed' not in session:
        session['exam_seed'] = build_exam_seed(
            session['user_id'],
            session['exam_subject'],
            datetime.now().strftime('%Y-%m-%d'),
            str(session.get('exam_schedule_id', '')),
        )
    session['question_number'] = 1
    session['current_difficulty'] = 'MEDIUM'
    session['total_viva_points'] = 0.0
    session['viva_feedback_list'] = []
    session['asked_viva_ids'] = []
    session.pop('current_viva_question', None); session.pop('current_viva_question_id', None); session.pop('current_viva_keywords', None)
    return redirect(url_for('viva'))

@app.route('/viva', methods=['GET','POST'])
@student_required
def viva():
    if 'exam_subject' not in session or 'question_number' not in session:
        flash('Start exam from student dashboard.', 'warning'); return redirect(url_for('student_dashboard'))
    if session.get('proctoring_terminated'):
        return redirect(url_for('result'))
    subject = session['exam_subject']; qn = int(session['question_number']); diff = session.get('current_difficulty', 'MEDIUM')
    if qn > VIVA_QUESTIONS: return redirect(url_for('result'))

    if request.method == 'POST':
        ans = request.form.get('answer', '').strip()
        if not ans:
            flash('Please select an option before submitting.', 'danger')
            return render_template(
                'viva.html',
                subject=subject,
                question=session.get('current_viva_question',''),
                question_number=qn,
                total_questions=VIVA_QUESTIONS,
                difficulty=diff,
                options=session.get('current_viva_options', []),
            )
        score10, feedback, is_correct = eval_viva(ans, session.get('current_viva_correct_answer', ''))
        session['total_viva_points'] = float(session.get('total_viva_points', 0.0)) + score10
        vfb = list(session.get('viva_feedback_list', [])); vfb.append(feedback); session['viva_feedback_list'] = vfb
        if not is_correct:
            weak = list(session.get('weak_areas', []))
            qtxt = (session.get('current_viva_question', '') or '').strip()
            if qtxt:
                weak.append(f"Viva: {qtxt[:110]}")
            session['weak_areas'] = weak
        get_db().execute(
            """
            INSERT INTO viva_attempts
            (user_id, subject, question_id, question_text, selected_answer, correct_answer, is_correct, date)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session['user_id'],
                subject,
                session.get('current_viva_question_id'),
                session.get('current_viva_question', ''),
                ans,
                session.get('current_viva_correct_answer', ''),
                1 if is_correct else 0,
                datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            ),
        )
        get_db().commit()

        if qn >= VIVA_QUESTIONS:
            avg10 = float(session.get('total_viva_points', 0.0)) / VIVA_QUESTIONS
            viva_score = round((avg10/10.0) * VIVA_MAX_MARKS)
            coding_score = int(session.get('coding_score', 0)); total_score = int(coding_score + viva_score)
            plagiarism_flag = int(session.get('plagiarism_detected', 0))
            breakdown = dict(session.get('coding_breakdown', {'major_50': 0, 'minor_20': 0}))
            weak_area_text = build_weak_area_text(session.get('weak_areas', []))
            cur = get_db().execute(
                'INSERT INTO exam_results (user_id,subject,coding_score,viva_score,total_score,plagiarism_flag,date,seed_value,coding_major_score,coding_minor_score,weak_areas,proctoring_status,termination_reason,warning_count) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (
                    session['user_id'],
                    subject,
                    coding_score,
                    viva_score,
                    total_score,
                    plagiarism_flag,
                    datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    session.get('exam_seed'),
                    int(breakdown.get('major_50', 0)),
                    int(breakdown.get('minor_20', 0)),
                    weak_area_text,
                    'clear',
                    '',
                    get_proctoring_warning_count(),
                ),
            )
            result_id = cur.lastrowid
            # Mark scheduled exam as completed after student finishes full coding + viva flow.
            schedule_id = session.get('exam_schedule_id')
            if schedule_id:
                get_db().execute(
                    "UPDATE exam_schedules SET status='completed' WHERE id=? AND student_id=?",
                    (schedule_id, session['user_id'])
                )
            get_db().commit()
            session['latest_result'] = {
                **build_result_payload(
                    result_id,
                    subject,
                    coding_score,
                    viva_score,
                    total_score,
                    weak_area_text,
                    plagiarism_flag,
                    proctoring_status='clear',
                    termination_reason='',
                ),
                'feedback': ' | '.join(vfb[-3:]) if vfb else 'Keep practicing.',
            }
            clear_exam_state(); return redirect(url_for('result'))

        session['question_number'] = qn + 1
        session['current_difficulty'] = next_diff(score10)
        session.pop('current_viva_question', None); session.pop('current_viva_question_id', None); session.pop('current_viva_keywords', None)
        session.pop('current_viva_options', None); session.pop('current_viva_correct_answer', None)
        flash('Answer submitted. Moving to the next question.', 'info')
        return redirect(url_for('viva'))

    cq = session.get('current_viva_question')
    if not cq:
        asked = list(session.get('asked_viva_ids', []))
        row = select_viva_q(subject, diff, asked, session.get('exam_seed', 'default-seed'), qn)
        if row is None:
            flash(f'Not enough viva questions for {subject} at {diff}. Ask admin to add more.', 'warning')
            return redirect(url_for('student_dashboard'))
        try:
            opts = json.loads(row['options'] or '[]')
            if not isinstance(opts, list) or len(opts) < 2:
                opts = [row['correct_answer'] or 'Correct Option', 'Option B', 'Option C', 'Option D']
        except json.JSONDecodeError:
            opts = [row['correct_answer'] or 'Correct Option', 'Option B', 'Option C', 'Option D']
        session['current_viva_question'] = row['question']
        session['current_viva_question_id'] = row['id']
        session['current_viva_options'] = opts
        session['current_viva_correct_answer'] = row['correct_answer'] or ''
        session['current_viva_keywords'] = row['correct_answer'] or ''
        asked.append(row['id']); session['asked_viva_ids'] = asked; cq = row['question']

    return render_template(
        'viva.html',
        subject=subject,
        question=cq,
        question_number=qn,
        total_questions=VIVA_QUESTIONS,
        difficulty=diff,
        options=session.get('current_viva_options', []),
    )

@app.route('/result')
@student_required
def result():
    r = session.get('latest_result')
    if not r:
        flash('No recent result found.', 'warning'); return redirect(url_for('student_dashboard'))
    return render_template('result.html', result=r)

@app.route('/download_report/<int:result_id>')
@login_required
def download_report(result_id):
    row = get_db().execute(
        """
        SELECT er.id, er.user_id, er.subject, er.coding_score, er.viva_score, er.total_score,
               er.plagiarism_flag, er.date, er.seed_value, er.coding_major_score,
               er.coding_minor_score, er.weak_areas, er.proctoring_status,
               er.termination_reason, er.warning_count, u.username, u.email
        FROM exam_results er
        JOIN users u ON u.id = er.user_id
        WHERE er.id = ?
        """,
        (result_id,),
    ).fetchone()
    if not row:
        flash('Report not found.', 'danger')
        return redirect(role_home(session.get('role', 'student')))
    if session.get('role') == 'student' and int(row['user_id']) != int(session.get('user_id')):
        flash('You are not allowed to download this report.', 'danger')
        return redirect(url_for('student_dashboard'))

    pdf_buffer = generate_report_pdf(row)
    safe_name = ''.join(ch if ch.isalnum() else '_' for ch in (row['username'] or 'student'))
    filename = f"report_{safe_name}_{row['id']}.pdf"
    return send_file(pdf_buffer, as_attachment=True, download_name=filename, mimetype='application/pdf')

@app.route('/admin_dashboard')
@admin_required
def admin_dashboard():
    db = get_db()
    total_users = db.execute("SELECT COUNT(*) c FROM users").fetchone()['c']
    total_students = db.execute("SELECT COUNT(*) c FROM users WHERE role='student'").fetchone()['c']
    total_admins = db.execute(
        "SELECT COUNT(*) c FROM users WHERE role='admin' AND admin_approval_status='approved'"
    ).fetchone()['c']
    pending_admin_requests = db.execute(
        "SELECT COUNT(*) c FROM users WHERE role='admin' AND admin_approval_status='pending'"
    ).fetchone()['c']
    total_attempts = db.execute('SELECT COUNT(*) c FROM exam_results').fetchone()['c']
    avg = db.execute('SELECT AVG(total_score) a FROM exam_results').fetchone()['a']
    avg_score_all = round(float(avg),2) if avg else None

    subject_summary = db.execute(
        """
        SELECT
            subject,
            COUNT(*) attempts,
            AVG(coding_score) coding_avg,
            AVG(viva_score) viva_avg,
            AVG(total_score) total_avg,
            SUM(CASE WHEN total_score >= ? THEN 1 ELSE 0 END) AS pass_count
        FROM exam_results
        GROUP BY subject
        ORDER BY subject
        """,
        (PASS_THRESHOLD,),
    ).fetchall()
    subject_labels = [r['subject'] for r in subject_summary]
    subject_avg_scores = [round(float(r['total_avg']), 2) if r['total_avg'] is not None else 0 for r in subject_summary]
    plagiarism_count = db.execute(
        "SELECT COUNT(*) AS c FROM exam_results WHERE plagiarism_flag=1"
    ).fetchone()['c']
    terminated_count = db.execute(
        "SELECT COUNT(*) AS c FROM exam_results WHERE proctoring_status='terminated'"
    ).fetchone()['c']
    pass_fail_counts = db.execute(
        """
        SELECT
            SUM(CASE WHEN total_score >= ? THEN 1 ELSE 0 END) AS pass_count,
            SUM(CASE WHEN total_score < ? THEN 1 ELSE 0 END) AS fail_count
        FROM exam_results
        """,
        (PASS_THRESHOLD, PASS_THRESHOLD),
    ).fetchone()
    pass_count = int(pass_fail_counts['pass_count'] or 0)
    fail_count = int(pass_fail_counts['fail_count'] or 0)

    student_summary = db.execute("""
        SELECT u.id,u.username,u.email,COUNT(er.id) attempts,AVG(er.total_score) avg_total
        FROM users u LEFT JOIN exam_results er ON er.user_id=u.id
        WHERE u.role='student' GROUP BY u.id,u.username,u.email ORDER BY u.username""").fetchall()

    exam_log = db.execute("""
        SELECT er.id, u.username,u.email,er.subject,er.coding_score,er.viva_score,er.total_score,er.plagiarism_flag,er.seed_value,er.date,er.proctoring_status,er.termination_reason,er.warning_count
        FROM exam_results er JOIN users u ON u.id=er.user_id ORDER BY er.id DESC""").fetchall()
    proctoring_events = db.execute(
        """
        SELECT pe.created_at, u.username, pe.subject, pe.page, pe.event_type, pe.severity, pe.details
        FROM proctoring_events pe
        JOIN users u ON u.id = pe.user_id
        ORDER BY pe.id DESC
        LIMIT 50
        """
    ).fetchall()

    most_failed_coding = db.execute(
        """
        SELECT question_title, COUNT(*) AS fail_count
        FROM coding_submissions
        WHERE obtained_score < marks
        GROUP BY coding_question_id, question_title
        ORDER BY fail_count DESC, question_title
        LIMIT 1
        """
    ).fetchone()
    most_failed_viva = db.execute(
        """
        SELECT question_text, COUNT(*) AS fail_count
        FROM viva_attempts
        WHERE is_correct = 0
        GROUP BY question_text
        ORDER BY fail_count DESC, question_text
        LIMIT 1
        """
    ).fetchone()
    top_performers = db.execute(
        """
        SELECT u.username, u.email, AVG(er.total_score) AS avg_total, COUNT(er.id) AS attempts
        FROM exam_results er
        JOIN users u ON u.id = er.user_id
        GROUP BY u.id, u.username, u.email
        ORDER BY avg_total DESC, attempts DESC
        LIMIT 5
        """
    ).fetchall()

    students = db.execute(
        "SELECT id, username, email FROM users WHERE role='student' ORDER BY username"
    ).fetchall()
    schedules = db.execute(
        """
        SELECT es.id, es.subject, es.start_time, es.end_time, es.status, u.username, u.email
        FROM exam_schedules es
        JOIN users u ON u.id = es.student_id
        ORDER BY es.id DESC
        """
    ).fetchall()

    return render_template('admin_dashboard.html', total_users=total_users, total_students=total_students,
        total_admins=total_admins, pending_admin_requests=pending_admin_requests,
        total_attempts=total_attempts, avg_score_all=avg_score_all, subject_summary=subject_summary,
        student_summary=student_summary, exam_log=exam_log, students=students, subjects=get_subjects(),
        schedules=schedules, subject_labels=subject_labels, subject_avg_scores=subject_avg_scores,
        plagiarism_count=plagiarism_count, pass_count=pass_count, fail_count=fail_count,
        most_failed_coding=most_failed_coding, most_failed_viva=most_failed_viva, top_performers=top_performers,
        terminated_count=terminated_count, proctoring_events=proctoring_events)

@app.route('/main_admin_portal')
@main_admin_required
def main_admin_portal():
    db = get_db()
    pending_admins = db.execute(
        """
        SELECT id, username, email, role, admin_approval_status
        FROM users
        WHERE role='admin' AND admin_approval_status='pending'
        ORDER BY id DESC
        """
    ).fetchall()
    approved_admins = db.execute(
        """
        SELECT id, username, email, is_main_admin, admin_approval_status
        FROM users
        WHERE role='admin' AND admin_approval_status='approved'
        ORDER BY is_main_admin DESC, username
        """
    ).fetchall()
    rejected_admins = db.execute(
        """
        SELECT id, username, email
        FROM users
        WHERE role='admin' AND admin_approval_status='rejected'
        ORDER BY id DESC
        """
    ).fetchall()
    return render_template(
        'main_admin_portal.html',
        pending_admins=pending_admins,
        approved_admins=approved_admins,
        rejected_admins=rejected_admins,
    )

@app.route('/main_admin/approve/<int:user_id>', methods=['POST'])
@main_admin_required
def main_admin_approve(user_id):
    row = get_db().execute(
        "SELECT id, role, admin_approval_status FROM users WHERE id=?",
        (user_id,),
    ).fetchone()
    if not row or row['role'] != 'admin':
        flash('Admin request not found.', 'danger')
        return redirect(url_for('main_admin_portal'))
    execute_write_with_retry(
        "UPDATE users SET admin_approval_status='approved' WHERE id=?",
        (user_id,),
    )
    flash('Admin request approved.', 'success')
    return redirect(url_for('main_admin_portal'))

@app.route('/main_admin/reject/<int:user_id>', methods=['POST'])
@main_admin_required
def main_admin_reject(user_id):
    row = get_db().execute(
        "SELECT id, role, is_main_admin FROM users WHERE id=?",
        (user_id,),
    ).fetchone()
    if not row or row['role'] != 'admin':
        flash('Admin request not found.', 'danger')
        return redirect(url_for('main_admin_portal'))
    if int(row['is_main_admin'] or 0) == 1:
        flash('Main admin cannot be rejected.', 'danger')
        return redirect(url_for('main_admin_portal'))
    execute_write_with_retry(
        "UPDATE users SET admin_approval_status='rejected' WHERE id=?",
        (user_id,),
    )
    flash('Admin request rejected.', 'warning')
    return redirect(url_for('main_admin_portal'))

@app.route('/main_admin/revoke/<int:user_id>', methods=['POST'])
@main_admin_required
def main_admin_revoke(user_id):
    row = get_db().execute(
        "SELECT id, role, is_main_admin FROM users WHERE id=?",
        (user_id,),
    ).fetchone()
    if not row or row['role'] != 'admin':
        flash('Admin account not found.', 'danger')
        return redirect(url_for('main_admin_portal'))
    if int(row['is_main_admin'] or 0) == 1:
        flash('Main admin access cannot be revoked.', 'danger')
        return redirect(url_for('main_admin_portal'))
    execute_write_with_retry(
        "UPDATE users SET admin_approval_status='rejected' WHERE id=?",
        (user_id,),
    )
    flash('Admin access revoked.', 'info')
    return redirect(url_for('main_admin_portal'))

@app.route('/admin/schedules/add', methods=['POST'])
@admin_required
def admin_add_schedule():
    student_ids_raw = request.form.getlist('student_ids')
    subject = request.form.get('subject', '').strip()
    start_time_raw = request.form.get('start_time', '').strip()
    end_time_raw = request.form.get('end_time', '').strip()

    student_ids = []
    for sid in student_ids_raw:
        sid = sid.strip()
        if sid.isdigit():
            student_ids.append(int(sid))

    if not (student_ids and subject and start_time_raw and end_time_raw):
        flash('All schedule fields are required.', 'danger')
        return redirect(url_for('admin_dashboard'))

    # Validate all selected students are real student accounts.
    placeholders = ','.join(['?'] * len(student_ids))
    valid_count = get_db().execute(
        f"SELECT COUNT(*) AS c FROM users WHERE role='student' AND id IN ({placeholders})",
        student_ids,
    ).fetchone()['c']
    if valid_count != len(student_ids):
        flash('One or more selected students are invalid.', 'danger')
        return redirect(url_for('admin_dashboard'))

    if subject not in get_subjects():
        flash('Invalid subject selected.', 'danger')
        return redirect(url_for('admin_dashboard'))

    try:
        start_dt = datetime.strptime(start_time_raw, '%Y-%m-%dT%H:%M')
        end_dt = datetime.strptime(end_time_raw, '%Y-%m-%dT%H:%M')
    except ValueError:
        flash('Invalid date/time format.', 'danger')
        return redirect(url_for('admin_dashboard'))

    if end_dt <= start_dt:
        flash('End time must be after start time.', 'danger')
        return redirect(url_for('admin_dashboard'))

    rows = []
    now_text = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    start_text = start_dt.strftime('%Y-%m-%d %H:%M')
    end_text = end_dt.strftime('%Y-%m-%d %H:%M')
    for student_id in student_ids:
        rows.append((student_id, subject, start_text, end_text, now_text))

    get_db().executemany(
        """
        INSERT INTO exam_schedules (student_id, subject, start_time, end_time, status, created_at)
        VALUES (?, ?, ?, ?, 'scheduled', ?)
        """,
        rows,
    )
    get_db().commit()
    flash(f'Exam scheduled successfully for {len(student_ids)} student(s).', 'success')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/schedules/delete/<int:schedule_id>', methods=['POST'])
@admin_required
def admin_delete_schedule(schedule_id):
    db = get_db()
    db.execute("DELETE FROM proctoring_events WHERE schedule_id=?", (schedule_id,))
    db.execute("DELETE FROM exam_schedules WHERE id=?", (schedule_id,))
    db.commit()
    flash('Scheduled exam deleted.', 'info')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/delete_student/<int:user_id>', methods=['POST'])
@admin_required
def delete_student(user_id):
    db = get_db(); u = db.execute('SELECT id,username,role FROM users WHERE id=?', (user_id,)).fetchone()
    if not u:
        flash('Student not found.', 'danger'); return redirect(url_for('admin_dashboard'))
    if u['role'] != 'student':
        flash('Only student accounts can be deleted.', 'danger'); return redirect(url_for('admin_dashboard'))
    db.execute('DELETE FROM proctoring_events WHERE user_id=?', (user_id,))
    db.execute('DELETE FROM exam_schedules WHERE student_id=?', (user_id,))
    db.execute('DELETE FROM coding_submissions WHERE user_id=?', (user_id,))
    db.execute('DELETE FROM exam_results WHERE user_id=?', (user_id,))
    db.execute('DELETE FROM viva_attempts WHERE user_id=?', (user_id,))
    db.execute('DELETE FROM results WHERE user_id=?', (user_id,))
    db.execute('DELETE FROM users WHERE id=?', (user_id,)); db.commit()
    flash(f"Student '{u['username']}' deleted successfully.", 'info')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/code_submissions')
@admin_required
def admin_code_submissions():
    rows = get_db().execute(
        """
        SELECT cs.id, u.username, u.email, cs.subject, cs.question_title, cs.marks,
               cs.passed_cases, cs.total_cases, cs.obtained_score, cs.submitted_code,
               cs.similarity_percent, cs.plagiarism_flag, cs.date
        FROM coding_submissions cs
        JOIN users u ON u.id = cs.user_id
        ORDER BY cs.id DESC
        """
    ).fetchall()
    return render_template('admin_code_submissions.html', submissions=rows)

@app.route('/admin/questions')
@admin_required
def manage_questions():
    rows = get_db().execute(
        'SELECT id,subject,difficulty,question,question_type,options,correct_answer FROM questions ORDER BY subject,difficulty,id'
    ).fetchall()
    return render_template('manage_questions.html', questions=rows)

@app.route('/admin/add_question', methods=['GET','POST'])
@admin_required
def add_question():
    if request.method == 'POST':
        subject = request.form.get('subject','').strip()
        difficulty = request.form.get('difficulty','').strip().upper()
        q = request.form.get('question','').strip()
        options_raw = request.form.get('options','').strip()
        correct_answer = request.form.get('correct_answer','').strip()
        if not subject or not difficulty or not q or not options_raw or not correct_answer:
            flash('All fields are required.', 'danger'); return render_template('add_question.html', subjects=SUBJECTS, difficulties=DIFFICULTIES)
        if difficulty not in DIFFICULTIES:
            flash('Invalid difficulty.', 'danger'); return render_template('add_question.html', subjects=SUBJECTS, difficulties=DIFFICULTIES)
        try:
            options = json.loads(options_raw)
        except json.JSONDecodeError:
            flash('Options must be a valid JSON array.', 'danger'); return render_template('add_question.html', subjects=SUBJECTS, difficulties=DIFFICULTIES)
        if not isinstance(options, list) or len(options) < 2:
            flash('Options must contain at least 2 choices.', 'danger'); return render_template('add_question.html', subjects=SUBJECTS, difficulties=DIFFICULTIES)
        options = [str(o).strip() for o in options if str(o).strip()]
        if correct_answer not in options:
            flash('Correct answer must be one of the options.', 'danger'); return render_template('add_question.html', subjects=SUBJECTS, difficulties=DIFFICULTIES)
        get_db().execute(
            "INSERT INTO questions (subject,difficulty,question,keywords,question_type,options,correct_answer) VALUES (?,?,?,?, 'MCQ', ?, ?)",
            (subject,difficulty,q,correct_answer,json.dumps(options),correct_answer)
        ); get_db().commit()
        flash('MCQ viva question added successfully.', 'success'); return redirect(url_for('manage_questions'))
    return render_template('add_question.html', subjects=SUBJECTS, difficulties=DIFFICULTIES)

@app.route('/admin/edit_question/<int:question_id>', methods=['GET','POST'])
@admin_required
def edit_question(question_id):
    db = get_db(); row = db.execute('SELECT * FROM questions WHERE id=?', (question_id,)).fetchone()
    if not row:
        flash('Question not found.', 'danger'); return redirect(url_for('manage_questions'))
    if request.method == 'POST':
        subject = request.form.get('subject','').strip()
        difficulty = request.form.get('difficulty','').strip().upper()
        q = request.form.get('question','').strip()
        options_raw = request.form.get('options','').strip()
        correct_answer = request.form.get('correct_answer','').strip()
        if not subject or not difficulty or not q or not options_raw or not correct_answer:
            flash('All fields are required.', 'danger'); return render_template('edit_question.html', question=row, subjects=SUBJECTS, difficulties=DIFFICULTIES)
        if difficulty not in DIFFICULTIES:
            flash('Invalid difficulty.', 'danger'); return render_template('edit_question.html', question=row, subjects=SUBJECTS, difficulties=DIFFICULTIES)
        try:
            options = json.loads(options_raw)
        except json.JSONDecodeError:
            flash('Options must be a valid JSON array.', 'danger'); return render_template('edit_question.html', question=row, subjects=SUBJECTS, difficulties=DIFFICULTIES)
        if not isinstance(options, list) or len(options) < 2:
            flash('Options must contain at least 2 choices.', 'danger'); return render_template('edit_question.html', question=row, subjects=SUBJECTS, difficulties=DIFFICULTIES)
        options = [str(o).strip() for o in options if str(o).strip()]
        if correct_answer not in options:
            flash('Correct answer must be one of the options.', 'danger'); return render_template('edit_question.html', question=row, subjects=SUBJECTS, difficulties=DIFFICULTIES)
        db.execute(
            "UPDATE questions SET subject=?,difficulty=?,question=?,keywords=?,question_type='MCQ',options=?,correct_answer=? WHERE id=?",
            (subject,difficulty,q,correct_answer,json.dumps(options),correct_answer,question_id)
        ); db.commit()
        flash('MCQ viva question updated.', 'success'); return redirect(url_for('manage_questions'))
    return render_template('edit_question.html', question=row, subjects=SUBJECTS, difficulties=DIFFICULTIES)

@app.route('/admin/delete_question/<int:question_id>', methods=['POST'])
@admin_required
def delete_question(question_id):
    get_db().execute('DELETE FROM questions WHERE id=?', (question_id,)); get_db().commit()
    flash('Viva question deleted.', 'info'); return redirect(url_for('manage_questions'))

@app.route('/admin/coding_questions')
@admin_required
def admin_manage_coding():
    rows = get_db().execute('SELECT * FROM coding_questions ORDER BY subject, marks DESC, id').fetchall()
    return render_template('admin_manage_coding.html', coding_questions=rows)

@app.route('/admin/add_coding_question', methods=['GET','POST'])
@admin_required
def admin_add_coding_question():
    if request.method == 'POST':
        subject = request.form.get('subject','').strip()
        difficulty = request.form.get('difficulty','').strip().upper()
        title = request.form.get('title','').strip()
        desc = request.form.get('description','').strip()
        sample_input = request.form.get('sample_input','').strip()
        sample_output = request.form.get('sample_output','').strip()
        marks_raw = request.form.get('marks','').strip()
        tc_raw = request.form.get('test_cases','').strip()
        if not all([subject,difficulty,title,desc,sample_input,sample_output,marks_raw,tc_raw]):
            flash('All fields are required.', 'danger'); return render_template('add_coding_question.html', subjects=SUBJECTS, difficulties=DIFFICULTIES)
        if difficulty not in DIFFICULTIES:
            flash('Invalid difficulty.', 'danger'); return render_template('add_coding_question.html', subjects=SUBJECTS, difficulties=DIFFICULTIES)
        try: marks = int(marks_raw)
        except ValueError:
            flash('Marks must be an integer.', 'danger'); return render_template('add_coding_question.html', subjects=SUBJECTS, difficulties=DIFFICULTIES)
        if marks not in (MAJOR_MARKS, MINOR_MARKS):
            flash('Marks must be 50 (Major) or 20 (Minor).', 'danger'); return render_template('add_coding_question.html', subjects=SUBJECTS, difficulties=DIFFICULTIES)
        cases = parse_cases(tc_raw)
        if not cases:
            flash('Test cases must be valid JSON list with input/output.', 'danger'); return render_template('add_coding_question.html', subjects=SUBJECTS, difficulties=DIFFICULTIES)
        get_db().execute(
            'INSERT INTO coding_questions (subject,difficulty,title,description,marks,test_cases,sample_input,sample_output) VALUES (?,?,?,?,?,?,?,?)',
            (subject,difficulty,title,desc,marks,json.dumps(cases),sample_input,sample_output)
        ); get_db().commit()
        flash('Coding question added.', 'success'); return redirect(url_for('admin_manage_coding'))
    return render_template('add_coding_question.html', subjects=SUBJECTS, difficulties=DIFFICULTIES)

@app.route('/admin/edit_coding_question/<int:question_id>', methods=['GET','POST'])
@admin_required
def admin_edit_coding_question(question_id):
    db = get_db(); row = db.execute('SELECT * FROM coding_questions WHERE id=?', (question_id,)).fetchone()
    if not row:
        flash('Coding question not found.', 'danger'); return redirect(url_for('admin_manage_coding'))
    if request.method == 'POST':
        subject = request.form.get('subject','').strip(); difficulty = request.form.get('difficulty','').strip().upper()
        title = request.form.get('title','').strip(); desc = request.form.get('description','').strip()
        sample_input = request.form.get('sample_input','').strip()
        sample_output = request.form.get('sample_output','').strip()
        marks_raw = request.form.get('marks','').strip(); tc_raw = request.form.get('test_cases','').strip()
        if not all([subject,difficulty,title,desc,sample_input,sample_output,marks_raw,tc_raw]):
            flash('All fields are required.', 'danger'); return render_template('edit_coding_question.html', question=row, subjects=SUBJECTS, difficulties=DIFFICULTIES)
        try: marks = int(marks_raw)
        except ValueError:
            flash('Marks must be an integer.', 'danger'); return render_template('edit_coding_question.html', question=row, subjects=SUBJECTS, difficulties=DIFFICULTIES)
        if marks not in (MAJOR_MARKS, MINOR_MARKS) or difficulty not in DIFFICULTIES:
            flash('Invalid difficulty or marks.', 'danger'); return render_template('edit_coding_question.html', question=row, subjects=SUBJECTS, difficulties=DIFFICULTIES)
        cases = parse_cases(tc_raw)
        if not cases:
            flash('Test cases must be valid JSON list with input/output.', 'danger'); return render_template('edit_coding_question.html', question=row, subjects=SUBJECTS, difficulties=DIFFICULTIES)
        db.execute('UPDATE coding_questions SET subject=?,difficulty=?,title=?,description=?,marks=?,test_cases=?,sample_input=?,sample_output=? WHERE id=?',
            (subject,difficulty,title,desc,marks,json.dumps(cases),sample_input,sample_output,question_id)); db.commit()
        flash('Coding question updated.', 'success'); return redirect(url_for('admin_manage_coding'))
    return render_template('edit_coding_question.html', question=row, subjects=SUBJECTS, difficulties=DIFFICULTIES)

@app.route('/admin/delete_coding_question/<int:question_id>', methods=['POST'])
@admin_required
def admin_delete_coding_question(question_id):
    get_db().execute('DELETE FROM coding_questions WHERE id=?', (question_id,)); get_db().commit()
    flash('Coding question deleted.', 'info'); return redirect(url_for('admin_manage_coding'))

if __name__ == '__main__':
    port = int(os.getenv('PORT', '5000'))
    debug_mode = os.getenv('FLASK_DEBUG', '0') == '1'
    app.run(host='0.0.0.0', port=port, debug=debug_mode)
