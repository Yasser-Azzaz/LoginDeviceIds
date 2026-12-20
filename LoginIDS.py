import os
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
import cv2
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

DEVICE_IDS_FILE = "device_ids.txt"
BAD_IDS_FILE = "bad_ID.txt"
PACKAGE_NAME = "com.mobile.legends"
XML_FILENAME = "com.mobile.legends.v2.playerprefs.xml"

SHARED_PREFS_DIR = f"/data/data/{PACKAGE_NAME}/shared_prefs"
XML_PATH = f"{SHARED_PREFS_DIR}/{XML_FILENAME}"
REMOTE_TMP_XML = f"/data/local/tmp/{XML_FILENAME}"
TEMP_XML_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), XML_FILENAME)

EMU_SS_PATH = os.path.expanduser(r"~\Documents\XuanZhi\Pictures")
PHONE_SS_PATH = os.path.expanduser(r"~\Desktop\MlbbDeviceIdsSceenShots")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BAD_IMAGES_DIR = os.path.join(BASE_DIR, "bad_images")
RETRY_IMAGES_DIR = os.path.join(BASE_DIR, "retry_images")

# --- Threshold Settings ---
BAD_THRESHOLD = 0.90     # 90% for Bad IDs
RETRY_THRESHOLD = 0.75   # 75% for Retries

WAIT_TIMES = {"emulator": 22, "phone": 11}
LOG_FILE = "results.log"
MAX_IDS_TO_PROCESS = 20000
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
    """Run a shell command with root privileges, trying direct root adbd first then su."""
    # 1. Try direct shell (succeeds when adbd is already running as root)
    proc = run_cmd(["adb", "-s", device_id, "shell", shell_cmd], check=False)
    err_lower = (proc.stderr or "").lower()
    if proc.returncode == 0 and "not found" not in err_lower and "permission denied" not in err_lower:
        return proc

    # 2. Fallback to su -c (standard on rooted emulators/phones)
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
    """Attempt adb root without failing if the daemon uses su instead."""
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
    """Push XML, restore package ownership, enforce chmod 444 (read-only), and verify."""
    run_cmd(["adb", "-s", device_id, "push", TEMP_XML_FILE, REMOTE_TMP_XML], check=True)

    lock_cmd = (
        f"mkdir -p '{SHARED_PREFS_DIR}' && "
        f"PKG_UID=$(stat -c '%u' '/data/data/{PACKAGE_NAME}' 2>/dev/null || dumpsys package {PACKAGE_NAME} | awk -F= '/userId=/{print $2; exit}') && "
        f"APP_OWNER=\"${{PKG_UID}}:${{PKG_UID}}\" && "
        f"rm -f '{XML_PATH}' && "
        f"cp '{REMOTE_TMP_XML}' '{XML_PATH}' && "
        f"chown \"$APP_OWNER\" '{SHARED_PREFS_DIR}' '{XML_PATH}' 2>/dev/null || true && "
        f"chmod 444 '{XML_PATH}' && "
        f"rm -f '{REMOTE_TMP_XML}' && "
        f"MODE=$(stat -c '%a' '{XML_PATH}') && "
        f"test \"$MODE\" = '444' && "
        f"grep -q \">{expected_id}</string>\" '{XML_PATH}' && "
        f"ls -l '{XML_PATH}'"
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


def take_screenshot(device_id, filename, device_type):
    remote_path = f"/sdcard/Pictures/{filename}.png"
    run_cmd(["adb", "-s", device_id, "shell", "mkdir", "-p", "/sdcard/Pictures"], check=False)
    run_cmd(["adb", "-s", device_id, "shell", "screencap", "-p", remote_path], check=True)
    save_dir = PHONE_SS_PATH if device_type == "Phone" else EMU_SS_PATH
    os.makedirs(save_dir, exist_ok=True)
    local_path = os.path.join(save_dir, f"{filename}.png")
    run_cmd(["adb", "-s", device_id, "pull", remote_path, local_path], check=True)
    run_cmd(["adb", "-s", device_id, "shell", "rm", "-f", remote_path], check=False)
    return local_path


def write_log(line):
    with open(LOG_FILE, "a", encoding="utf-8") as log:
        log.write(line + "\n")


def write_bad_id(device_id_value):
    with open(BAD_IDS_FILE, "a", encoding="utf-8") as f:
        f.write(device_id_value + "\n")


# ──────────────────────────────────────────────
# IMAGE VERIFICATION
# ──────────────────────────────────────────────

def load_images_from_dir(directory):
    os.makedirs(directory, exist_ok=True)
    refs = []
    for fname in sorted(os.listdir(directory)):
        if fname.lower().endswith((".png", ".jpg", ".jpeg")):
            path = os.path.join(directory, fname)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                refs.append((fname, img))
    return refs


def check_match(img_path, reference_list, threshold):
    shot = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if shot is None:
        return False, None, 0.0
    for ref_name, ref_gray in reference_list:
        h, w = ref_gray.shape
        shot_resized = cv2.resize(shot, (w, h))
        score, _ = ssim(shot_resized, ref_gray, full=True)
        if score >= threshold:
            return True, ref_name, score
    return False, None, 0.0


# ──────────────────────────────────────────────
# MAIN LOOP
# ──────────────────────────────────────────────

def handle_device(device_id, device_type, ids):
    wait_time = WAIT_TIMES[device_type.lower()]
    screenshot_path = EMU_SS_PATH if device_type == "Emulator" else PHONE_SS_PATH

    bad_refs = load_images_from_dir(BAD_IMAGES_DIR)
    retry_refs = load_images_from_dir(RETRY_IMAGES_DIR)
    print(f"✅ Loaded {len(bad_refs)} Bad triggers and {len(retry_refs)} Retry triggers.")

    prepare_adb_root(device_id)
    close_mlbb(device_id)
    pull_xml(device_id)

    for i, did in enumerate(tqdm(ids, desc="Processing", unit="id")):
        index = i + 1
        ss_full_path = os.path.join(screenshot_path, f"{index}.png")
        if os.path.exists(ss_full_path):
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

            temp_path = take_screenshot(device_id, f"_temp_{index}", device_type)
            close_mlbb(device_id)

            is_bad, b_name, b_score = check_match(temp_path, bad_refs, BAD_THRESHOLD)
            if is_bad:
                print(f"   [✘] BAD ID: Matched '{b_name}' ({b_score:.2%}). Saving to {BAD_IDS_FILE}.")
                write_bad_id(did)
                write_log(f"[BAD] ID {index} - {did} (Matched {b_name})")
                os.remove(temp_path)
                break

            is_retry, r_name, r_score = check_match(temp_path, retry_refs, RETRY_THRESHOLD)
            if is_retry:
                print(f"   [!] RETRY: Matched '{r_name}' ({r_score:.2%}). Re-locking & re-launching...")
                os.remove(temp_path)
                continue

            print(f"   [✓] Clean Screen. Saving as {index}.png")
            os.makedirs(screenshot_path, exist_ok=True)
            shutil.move(temp_path, ss_full_path)
            write_log(f"[OK] ID {index} - {did} (Attempts: {attempt})")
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