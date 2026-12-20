import os
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

DEVICE_IDS_FILE = "device_ids.txt"
PACKAGE_NAME = "com.mobile.legends"
XML_FILENAME = "com.mobile.legends.v2.playerprefs.xml"

SHARED_PREFS_DIR = f"/data/data/{PACKAGE_NAME}/shared_prefs"
XML_PATH = f"{SHARED_PREFS_DIR}/{XML_FILENAME}"
REMOTE_TMP_XML = f"/data/local/tmp/{XML_FILENAME}"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMP_XML_FILE = os.path.join(BASE_DIR, XML_FILENAME)

EMU_SS_ROOT = os.path.expanduser(r"~\Desktop\MlbbDeviceIdsSceenShots")
PHONE_SS_ROOT = os.path.expanduser(r"~\Desktop\MlbbDeviceIdsSceenShots")

BAD_IMAGES_DIR = os.path.join(BASE_DIR, "bad_images")
BANNED_IMAGES_DIR = os.path.join(BASE_DIR, "banned_images")
RETRY_IMAGES_DIR = os.path.join(BASE_DIR, "retry_images")

# --- Threshold & Loop Settings ---
BAD_THRESHOLD = 0.6
BANNED_THRESHOLD = 0.6
RETRY_THRESHOLD = 0.6
SCORE_MARGIN = 0.03       # Required gap when comparing against a competing retry hit
MAX_RETRIES_PER_ID = 99999999999999999999999

# Optional center ROI crop (x1, y1, x2, y2) as fractions of image size; None = full frame
ROI_BOX = None  # Example for center dialogs: (0.15, 0.20, 0.85, 0.80)

WAIT_TIMES = {"emulator": 22, "phone": 11}
LOG_FILE = "results.log"
MAX_IDS_TO_PROCESS = 20000000
TARGET_KEYS = {"JsonDeviceID", "__Java_JsonDeviceID__"}


# ──────────────────────────────────────────────
# ADB & FILE HELPERS
# ──────────────────────────────────────────────

def run_cmd(cmd, check=False, timeout=30):
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT: {proc.stdout.strip()}\n"
            f"STDERR: {proc.stderr.strip()}"
        )
    return proc


def run_root_shell(device_id, shell_cmd, check=True):
    proc = run_cmd(["adb", "-s", device_id, "shell", shell_cmd], check=False)
    err_lower = (proc.stderr or "").lower()
    if proc.returncode == 0 and "not found" not in err_lower and "permission denied" not in err_lower:
        return proc

    for su_cmd in (
        ["adb", "-s", device_id, "shell", "su", "-c", shell_cmd],
        ["adb", "-s", device_id, "shell", "su", "0", "-c", shell_cmd],
    ):
        proc = run_cmd(su_cmd, check=False)
        if proc.returncode == 0:
            return proc

    if check:
        raise RuntimeError(
            f"Root shell failed on {device_id}: {shell_cmd}\n"
            f"STDERR: {proc.stderr.strip()}"
        )
    return proc


def prepare_adb_root(device_id):
    proc = run_cmd(["adb", "-s", device_id, "root"], check=False)
    if "restarting adbd as root" in (proc.stdout + proc.stderr).lower():
        time.sleep(1.5)
        run_cmd(["adb", "-s", device_id, "wait-for-device"], check=False)


def list_devices():
    proc = run_cmd(["adb", "devices", "-l"], check=True)
    devices = []
    for line in proc.stdout.splitlines()[1:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2 or parts[1] != "device":
            continue
        device_id = parts[0]
        model_info = next((p for p in parts if p.startswith("model:")), "model:Unknown")
        model_name = model_info.split(":", 1)[1]
        device_type = "Emulator" if "emulator" in device_id.lower() or device_id.startswith("127.0.0.1:") else "Phone"
        devices.append((device_id, model_name, device_type))
    return devices


def choose_device(devices):
    print("\n📱 Connected Devices:")
    for i, (dev_id, model, dtype) in enumerate(devices):
        print(f"[{i}] {model} ({dtype}) - {dev_id}")
    while True:
        idx = input("\nSelect device: ").strip()
        if idx.isdigit() and 0 <= int(idx) < len(devices):
            return devices[int(idx)]
        print("⚠ Invalid selection.")


def read_ids():
    if not os.path.exists(DEVICE_IDS_FILE):
        return []
    with open(DEVICE_IDS_FILE, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()][:MAX_IDS_TO_PROCESS]


def pull_xml(device_id):
    stage_path = f"/data/local/tmp/pull_{XML_FILENAME}"
    run_root_shell(
        device_id,
        f"test -f '{XML_PATH}' && cp '{XML_PATH}' '{stage_path}' && chmod 644 '{stage_path}'",
        check=True,
    )
    run_cmd(["adb", "-s", device_id, "pull", stage_path, TEMP_XML_FILE], check=True)
    run_cmd(["adb", "-s", device_id, "shell", "rm", "-f", stage_path], check=False)


def update_device_id(device_id_value):
    tree = ET.parse(TEMP_XML_FILE)
    root = tree.getroot()
    updated = 0
    for elem in root.findall("string"):
        if elem.attrib.get("name") in TARGET_KEYS:
            elem.text = device_id_value
            updated += 1
    if updated == 0:
        raise ValueError(f"No {TARGET_KEYS} entries found in {TEMP_XML_FILE}")
    tree.write(TEMP_XML_FILE, encoding="utf-8", xml_declaration=True)


def push_xml_and_lock_readonly(device_id, expected_id):
    run_cmd(["adb", "-s", device_id, "push", TEMP_XML_FILE, REMOTE_TMP_XML], check=True)

    lock_cmd = (
        "mkdir -p '{prefs_dir}' && "
        "PKG_UID=$(stat -c '%u' '/data/data/{pkg}' 2>/dev/null || "
        "dumpsys package {pkg} | sed -n 's/.*userId=//p' | head -n 1) && "
        "APP_OWNER=\"${{PKG_UID}}:${{PKG_UID}}\" && "
        "rm -f '{xml_path}' && "
        "cp '{tmp_xml}' '{xml_path}' && "
        "chown \"$APP_OWNER\" '{prefs_dir}' '{xml_path}' 2>/dev/null || true && "
        "chmod 444 '{xml_path}' && "
        "rm -f '{tmp_xml}' && "
        "MODE=$(stat -c '%a' '{xml_path}') && "
        "test \"$MODE\" = '444' && "
        "grep -q \">{expected_id}</string>\" '{xml_path}' && "
        "ls -l '{xml_path}'"
    ).format(
        prefs_dir=SHARED_PREFS_DIR,
        pkg=PACKAGE_NAME,
        xml_path=XML_PATH,
        tmp_xml=REMOTE_TMP_XML,
        expected_id=expected_id,
    )
    proc = run_root_shell(device_id, lock_cmd, check=True)
    return proc.stdout.strip()


def launch_mlbb(device_id):
    run_cmd(["adb", "-s", device_id, "shell", "am", "force-stop", PACKAGE_NAME], check=False)
    time.sleep(0.5)
    run_cmd(
        [
            "adb", "-s", device_id, "shell", "monkey",
            "-p", PACKAGE_NAME,
            "-c", "android.intent.category.LAUNCHER",
            "1",
        ],
        check=True,
    )


def close_mlbb(device_id):
    run_cmd(["adb", "-s", device_id, "shell", "am", "force-stop", PACKAGE_NAME], check=False)


def take_screenshot(device_id, local_path):
    os.makedirs(os.path.dirname(local_path), exist_ok=True)

    proc = subprocess.run(
        ["adb", "-s", device_id, "exec-out", "screencap", "-p"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
    )
    if proc.returncode == 0 and proc.stdout.startswith(b"\x89PNG"):
        with open(local_path, "wb") as f:
            f.write(proc.stdout)
        return local_path

    remote_path = "/sdcard/Pictures/_login_check_tmp.png"
    run_cmd(["adb", "-s", device_id, "shell", "mkdir", "-p", "/sdcard/Pictures"], check=False)
    run_cmd(["adb", "-s", device_id, "shell", "screencap", "-p", remote_path], check=True)
    run_cmd(["adb", "-s", device_id, "pull", remote_path, local_path], check=True)
    run_cmd(["adb", "-s", device_id, "shell", "rm", "-f", remote_path], check=False)

    if not os.path.exists(local_path) or os.path.getsize(local_path) == 0:
        raise RuntimeError(f"Failed to capture valid screenshot at {local_path}")
    return local_path


def write_log(line):
    with open(LOG_FILE, "a", encoding="utf-8") as log:
        log.write(line + "\n")


# ──────────────────────────────────────────────
# IMAGE VERIFICATION
# ──────────────────────────────────────────────

def crop_roi(gray, roi_box):
    if not roi_box:
        return gray
    h, w = gray.shape
    x1, y1, x2, y2 = roi_box
    return gray[int(h * y1):int(h * y2), int(w * x1):int(w * x2)]


def resize_letterbox(gray, target_w, target_h):
    h, w = gray.shape
    if h == 0 or w == 0:
        return np.zeros((target_h, target_w), dtype=np.uint8)
    scale = min(target_w / w, target_h / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((target_h, target_w), dtype=np.uint8)
    top = (target_h - nh) // 2
    left = (target_w - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas


def load_images_from_dir(directory):
    os.makedirs(directory, exist_ok=True)
    refs = []
    for fname in sorted(os.listdir(directory)):
        if fname.lower().endswith((".png", ".jpg", ".jpeg")):
            path = os.path.join(directory, fname)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                refs.append((fname, crop_roi(img, ROI_BOX)))
    return refs


def best_reference_match(shot_gray, refs):
    best_name, best_score = None, -1.0
    for ref_name, ref_gray in refs:
        h, w = ref_gray.shape
        shot_aligned = resize_letterbox(shot_gray, w, h)
        score = float(ssim(shot_aligned, ref_gray, data_range=255))
        if score > best_score:
            best_name, best_score = ref_name, score
    return best_name, best_score


def classify_screenshot(img_path, bad_refs, banned_refs, retry_refs):
    shot = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if shot is None:
        raise RuntimeError(f"OpenCV could not decode screenshot: {img_path}")
    shot_roi = crop_roi(shot, ROI_BOX)

    b_name, b_score = best_reference_match(shot_roi, bad_refs) if bad_refs else (None, -1.0)
    bn_name, bn_score = best_reference_match(shot_roi, banned_refs) if banned_refs else (None, -1.0)
    r_name, r_score = best_reference_match(shot_roi, retry_refs) if retry_refs else (None, -1.0)

    final_hits = []
    if b_score >= BAD_THRESHOLD:
        final_hits.append(("bad", b_name, b_score))
    if bn_score >= BANNED_THRESHOLD:
        final_hits.append(("banned", bn_name, bn_score))
    retry_hit = r_score >= RETRY_THRESHOLD

    if final_hits and retry_hit:
        final_hits.sort(key=lambda item: item[2], reverse=True)
        top_label, top_name, top_score = final_hits[0]
        if r_score >= top_score + SCORE_MARGIN:
            return "retry", r_name, r_score, (b_score, bn_score, r_score)
        return top_label, top_name, top_score, (b_score, bn_score, r_score)

    if final_hits:
        final_hits.sort(key=lambda item: item[2], reverse=True)
        top_label, top_name, top_score = final_hits[0]
        return top_label, top_name, top_score, (b_score, bn_score, r_score)

    if retry_hit:
        return "retry", r_name, r_score, (b_score, bn_score, r_score)

    return "clean", "none", max(0.0, b_score, bn_score, r_score), (b_score, bn_score, r_score)


# ──────────────────────────────────────────────
# MAIN LOOP
# ──────────────────────────────────────────────

def handle_device(device_id, device_type, ids):
    wait_time = WAIT_TIMES[device_type.lower()]
    ss_root = EMU_SS_ROOT if device_type == "Emulator" else PHONE_SS_ROOT
    dirs = {
        "clean": os.path.join(ss_root, "clean"),
        "bad": os.path.join(ss_root, "bad"),
        "banned": os.path.join(ss_root, "banned"),
        "retry": os.path.join(ss_root, "retry"),
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    bad_refs = load_images_from_dir(BAD_IMAGES_DIR)
    banned_refs = load_images_from_dir(BANNED_IMAGES_DIR)
    retry_refs = load_images_from_dir(RETRY_IMAGES_DIR)
    print(
        f"✅ Loaded refs -> bad: {len(bad_refs)}, banned: {len(banned_refs)}, retry: {len(retry_refs)}"
    )

    prepare_adb_root(device_id)
    close_mlbb(device_id)
    pull_xml(device_id)

    for i, did in enumerate(tqdm(ids, desc="Processing", unit="id")):
        index = i + 1
        clean_dest = os.path.join(dirs["clean"], f"{index}.png")
        bad_dest = os.path.join(dirs["bad"], f"{index}.png")
        banned_dest = os.path.join(dirs["banned"], f"{index}.png")
        if os.path.exists(clean_dest) or os.path.exists(bad_dest) or os.path.exists(banned_dest):
            continue

        print(f"\n🔄 [{index}/{len(ids)}] ID: {did}")
        update_device_id(did)

        attempt = 0
        while True:
            attempt += 1
            close_mlbb(device_id)
            lock_info = push_xml_and_lock_readonly(device_id, did)
            print(f"   🔒 Locked 444: {lock_info}")

            launch_mlbb(device_id)
            time.sleep(wait_time)

            tmp_path = os.path.join(ss_root, f"_temp_{index}.png")
            take_screenshot(device_id, tmp_path)
            close_mlbb(device_id)

            label, ref_name, score, (b_s, bn_s, r_s) = classify_screenshot(
                tmp_path, bad_refs, banned_refs, retry_refs
            )
            print(
                f"   📊 Scores -> bad={b_s:.2%}, banned={bn_s:.2%}, retry={r_s:.2%} "
                f"=> {label.upper()} ({ref_name})"
            )

            if label == "bad":
                shutil.move(tmp_path, bad_dest)
                write_log(f"[BAD] ID {index} - {did} (attempts={attempt}, ref={ref_name}, score={score:.2%})")
                break

            if label == "banned":
                shutil.move(tmp_path, banned_dest)
                write_log(f"[BANNED] ID {index} - {did} (attempts={attempt}, ref={ref_name}, score={score:.2%})")
                break

            if label == "retry":
                retry_dest = os.path.join(dirs["retry"], f"{index}_try{attempt}.png")
                shutil.move(tmp_path, retry_dest)
                write_log(f"[RETRY] ID {index} try {attempt} - {did} (ref={ref_name}, score={score:.2%})")
                if attempt >= MAX_RETRIES_PER_ID:
                    print(f"   ⚠ Reached MAX_RETRIES_PER_ID ({MAX_RETRIES_PER_ID}). Moving to next ID.")
                    break
                continue

            shutil.move(tmp_path, clean_dest)
            write_log(f"[CLEAN] ID {index} - {did} (attempts={attempt}, score={score:.2%})")
            break


def main():
    devices = list_devices()
    if not devices:
        print("⚠ No ADB devices in 'device' state.")
        return
    selected_id, _, selected_type = choose_device(devices)
    ids = read_ids()
    if not ids:
        print(f"⚠ No IDs found in {DEVICE_IDS_FILE}.")
        return
    handle_device(selected_id, selected_type, ids)


if __name__ == "__main__":
    main()