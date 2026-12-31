#!/usr/bin/env python3
"""Upload signed .aab, en-US store listing, icon, feature graphic, and phone screenshots to Google Play."""
import argparse
import os
import sys
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from googleapiclient.errors import HttpError

SHORT_DESC = "Offline 2-step Qwen-Image-2.1 AI studio on-device via Vulkan W4A8 & OpenCL."

FULL_DESC = """Run Qwen-Image-2.1 completely offline on your Android phone — no cloud servers, no subscriptions, and full privacy.

Key Features:
• Fast 2-Step Generation (DMD2): Distilled Qwen-Image-2.1 generates crisp Text-to-Image and Image-to-Image edits in just 2 denoising steps.
• Layer-by-Layer Streaming (.asft): Streams transformer layers directly from storage (~745 MiB DiT peak RAM), running smoothly even on 8 GB RAM smartphones with zero out-of-memory crashes.
• Multi-Backend Hardware Acceleration: Automatically selects the fastest accelerator for your SoC — Vulkan 1.3 hardware W4A8 / W8A8 (OpSDot dp4a) for Google Pixel, MediaTek Dimensity, and Adreno; OpenCL for Snapdragon; Qualcomm Hexagon NPU (QNN HTP); and ARM64 NEON CPU fallback.
• Multi-Reference Image Editing: Select up to 5 reference photos to restyle outfits, hairstyles, weather, lighting, or backgrounds while preserving subject identity.
• Flexible Resolutions: Common aspect ratio presets from 256x256 up to 720p and 1080p, plus custom width/height (multiples of 32).
• Built-in Model Manager: One-tap resumable, SHA-256 verified downloads from Hugging Face (choose 4-bit Q4 or 8-bit Q8 DiT, and Qwen3-VL-8B or lightweight Qwen3-VL-4B text encoder).
• Persistent History & Export: Track active jobs, view exact processing times, save results directly to your Gallery or custom folders, and tap Re-run to reload any previous prompt, seed, size, and reference images back into the editor.

Model Sources & Open-Source Attribution:
This app is an independent open-source on-device Android runtime and demo client. All underlying AI models originate from their respective authors on Hugging Face:
• Original Base Model — Qwen-Image-2.1 (Alibaba Qwen Team): https://huggingface.co/Qwen/Qwen-Image-2.1
• DMD2 2-Step Distillation LoRA: https://huggingface.co/linoyts/Qwen-Image-2.1-DMD2-2steps
• ASFT Streaming Weights (.asft): https://huggingface.co/evankuo/ASFT
• Text Encoder & Tiny VAE (MNN): https://huggingface.co/evankuo/Qwen-Image-2.1-MNN
• Open-Source Android App & C++ Engine (GitHub): https://github.com/scsonic/libQwenImage21

Requirements:
• arm64-v8a Android 8.0+ device
• 8 GB+ RAM recommended (with Q4 .asft DiT + Qwen3-VL-4B)
• ~7.5 GB free storage for model weights (downloaded on first launch)
"""

RELEASE_NOTES = (
    "v1.0.2: Added full upstream model attribution links (Qwen-Image-2.1 Hugging Face, "
    "DMD2 2-Step HF, ASFT HF, and GitHub) in app and store listing, plus uses-native-library "
    "declarations for Pixel/Snapdragon OpenCL and Hexagon NPU."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="Google Play Service Account JSON path")
    ap.add_argument("--aab", required=True, help="Signed release .aab path")
    ap.add_argument("--package", default="com.scsonic.qwenimage21")
    ap.add_argument("--track", default="production", choices=["internal", "alpha", "beta", "production"])
    ap.add_argument("--icon", required=True)
    ap.add_argument("--feature", required=True)
    ap.add_argument("--screenshots", nargs="+", required=True)
    args = ap.parse_args()

    creds = service_account.Credentials.from_service_account_file(
        args.json, scopes=["https://www.googleapis.com/auth/androidpublisher"]
    )
    svc = build("androidpublisher", "v3", credentials=creds)
    pkg = args.package

    edit = svc.edits().insert(packageName=pkg, body={}).execute()
    eid = edit["id"]
    print(f"[Play] Created edit {eid} for {pkg}", flush=True)

    # 1. Upload signed .aab bundle
    media_aab = MediaFileUpload(args.aab, mimetype="application/octet-stream", resumable=True)
    bundle = svc.edits().bundles().upload(packageName=pkg, editId=eid, media_body=media_aab).execute()
    vcode = bundle["versionCode"]
    print(f"[Play] Uploaded bundle: versionCode={vcode}, sha256={bundle.get('sha256')}", flush=True)

    # 2. Update en-US store listing text
    svc.edits().listings().update(
        packageName=pkg,
        editId=eid,
        language="en-US",
        body={
            "language": "en-US",
            "title": "Android Qwen Image 2.1",
            "shortDescription": SHORT_DESC,
            "fullDescription": FULL_DESC.strip(),
        },
    ).execute()
    print("[Play] Updated en-US store listing metadata", flush=True)

    # 3. Upload App Icon (512x512)
    svc.edits().images().deleteall(packageName=pkg, editId=eid, language="en-US", imageType="icon").execute()
    svc.edits().images().upload(
        packageName=pkg, editId=eid, language="en-US", imageType="icon",
        media_body=MediaFileUpload(args.icon, mimetype="image/png"),
    ).execute()
    print(f"[Play] Uploaded icon: {os.path.basename(args.icon)}", flush=True)

    # 4. Upload Feature Graphic (1024x500)
    svc.edits().images().deleteall(packageName=pkg, editId=eid, language="en-US", imageType="featureGraphic").execute()
    svc.edits().images().upload(
        packageName=pkg, editId=eid, language="en-US", imageType="featureGraphic",
        media_body=MediaFileUpload(args.feature, mimetype="image/png"),
    ).execute()
    print(f"[Play] Uploaded featureGraphic: {os.path.basename(args.feature)}", flush=True)

    # 5. Upload Phone Screenshots (up to 8)
    svc.edits().images().deleteall(packageName=pkg, editId=eid, language="en-US", imageType="phoneScreenshots").execute()
    for p in args.screenshots[:8]:
        svc.edits().images().upload(
            packageName=pkg, editId=eid, language="en-US", imageType="phoneScreenshots",
            media_body=MediaFileUpload(p, mimetype="image/png"),
        ).execute()
        print(f"[Play] Uploaded phoneScreenshot: {os.path.basename(p)}", flush=True)

    # 6. Assign track & commit
    def set_track(status: str):
        svc.edits().tracks().update(
            packageName=pkg,
            editId=eid,
            track=args.track,
            body={
                "track": args.track,
                "releases": [{
                    "name": f"1.0.0 (v{vcode})",
                    "versionCodes": [str(vcode)],
                    "status": status,
                    "releaseNotes": [{"language": "en-US", "text": RELEASE_NOTES}],
                }],
            },
        ).execute()

    final_status = "completed"
    try:
        set_track("completed")
        svc.edits().commit(packageName=pkg, editId=eid).execute()
    except HttpError as e:
        err_text = str(e)
        if "draft" in err_text.lower() or "cannot be completed" in err_text.lower() or "not yet been published" in err_text.lower():
            print(f"[Play] Switching release status to 'draft' ({err_text[:180]})...", flush=True)
            final_status = "draft"
            set_track("draft")
            svc.edits().commit(packageName=pkg, editId=eid).execute()
        else:
            print(f"[Play] Commit failed: {err_text}", file=sys.stderr)
            sys.exit(2)

    print(f"[Play] SUCCESS! Committed versionCode={vcode} to track='{args.track}' (status='{final_status}')!")


if __name__ == "__main__":
    main()
