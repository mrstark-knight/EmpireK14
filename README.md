# EmpireK14 (Android)
Same screen as the PC app, laid out for phones. Backend = the Python porter (Chaquopy) + a local web server; the UI is `app/src/main/python/ui/index.html` shown in a WebView.

## Build the APK on GitHub
1. Create a new GitHub repository and upload the **contents** of this folder (so `settings.gradle`, `app/` and `.github/` are at the top level of the repo).
2. Open the **Actions** tab -> *Build EmpireK14 APK* -> **Run workflow**.
3. When it is green, open the run and download the **EmpireK14-apk** artifact (a .zip containing `app-debug.apk`). Install it on the phone.
If the run fails, open the failed step and send me the last 30 lines of its log.

## Use
Choose the 2K26 mod (.zip, or all parts of a split .zip.001/.002 at once) -> tick pieces -> PORT -> **SAVE .PAC** (pick where to save). The 3D tab shows the result.
