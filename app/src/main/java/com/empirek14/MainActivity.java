package com.empirek14;

import android.app.Activity;
import android.content.ClipData;
import android.content.Intent;
import android.database.Cursor;
import android.net.Uri;
import android.os.Bundle;
import android.provider.DocumentsContract;
import android.provider.OpenableColumns;
import android.view.KeyEvent;
import android.view.WindowManager;
import android.webkit.JavascriptInterface;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Toast;
import com.chaquo.python.Python;
import com.chaquo.python.android.AndroidPlatform;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import org.json.JSONArray;
import org.json.JSONObject;

/** EmpireK14: the shared UI (python/ui/index.html) in a WebView, served by the Python backend on 127.0.0.1. Java only does file pickers and saving. */
public class MainActivity extends Activity {
    static final int REQ_PICK = 1, REQ_SAVE = 2, REQ_OUT = 3;
    WebView web;
    String pickKind = "mod", pendingPath = ""; Uri outUri = null;
    File work;

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        work = new File(getCacheDir(), "ek"); work.mkdirs();
        if (!Python.isStarted()) Python.start(new AndroidPlatform(this));
        int port = Python.getInstance().getModule("android_main").callAttr("start", work.getAbsolutePath()).toInt();
        web = new WebView(this);
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true); s.setDomStorageEnabled(true); s.setAllowFileAccess(false);
        web.setBackgroundColor(0xFF0A111D);
        web.setWebViewClient(new WebViewClient());
        web.addJavascriptInterface(new Bridge(), "Android");
        setContentView(web);
        web.loadUrl("http://127.0.0.1:" + port + "/");
    }

    /** called from the page (window.Android.*) */
    class Bridge {
        @JavascriptInterface public void pick(final String kind) {
            runOnUiThread(new Runnable() { public void run() {
                pickKind = kind;
                if (kind.equals("mod_dir")) { startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE), REQ_PICK); return; }
                Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                i.addCategory(Intent.CATEGORY_OPENABLE); i.setType("*/*");
                if (kind.startsWith("mod")) i.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
                startActivityForResult(i, REQ_PICK);
            }});
        }
        @JavascriptInterface public void chooseOut(final String name) {      // pick WHERE the .pac goes before porting
            runOnUiThread(new Runnable() { public void run() {
                Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT);
                i.addCategory(Intent.CATEGORY_OPENABLE); i.setType("application/octet-stream"); i.putExtra(Intent.EXTRA_TITLE, name);
                startActivityForResult(i, REQ_OUT);
            }});
        }
        @JavascriptInterface public void clearOut() { outUri = null; }
        @JavascriptInterface public void save(final String path, final String name) {
            if (outUri != null) { pendingPath = path; final Uri u = outUri; writeOut(path, u); return; }
            runOnUiThread(new Runnable() { public void run() {
                pendingPath = path;
                Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT);
                i.addCategory(Intent.CATEGORY_OPENABLE); i.setType("application/octet-stream"); i.putExtra(Intent.EXTRA_TITLE, name);
                startActivityForResult(i, REQ_SAVE);
            }});
        }
    }

    void js(final String code) { runOnUiThread(new Runnable() { public void run() { web.evaluateJavascript(code, null); } }); }

    String displayName(Uri u) {
        String n = null;
        try (Cursor c = getContentResolver().query(u, null, null, null, null)) {
            if (c != null && c.moveToFirst()) { int k = c.getColumnIndex(OpenableColumns.DISPLAY_NAME); if (k >= 0) n = c.getString(k); }
        } catch (Exception e) { }
        if (n == null || n.length() == 0) n = "file_" + System.currentTimeMillis();
        return n.replace('/', '_');
    }

    @Override protected void onActivityResult(int req, int res, final Intent d) {
        super.onActivityResult(req, res, d);
        if (req == REQ_PICK) {
            if (res != RESULT_OK || d == null) { js("onNativePick('" + pickKind + "',[])"); return; }
            if (pickKind.equals("mod_dir") && d.getData() != null) {
                final Uri tree = d.getData(); final String kind0 = pickKind;
                new Thread(new Runnable() { public void run() {
                    try {
                        String id = DocumentsContract.getTreeDocumentId(tree);
                        String nm = id.contains(":") ? id.substring(id.lastIndexOf(':') + 1) : id; if (nm.contains("/")) nm = nm.substring(nm.lastIndexOf('/') + 1);
                        if (nm.length() == 0) nm = "mod";
                        File root = new File(new File(work, "uploads"), nm.replace('/', '_')); deleteAll(root); root.mkdirs();
                        copyTree(tree, id, root);
                        js("onNativePick('" + kind0 + "'," + new JSONArray().put(root.getAbsolutePath()).toString() + ")");
                    } catch (final Exception e) { js("nativeStat('Could not read the folder')"); toast("Could not read the folder: " + e); }
                }}).start();
                return;
            }
            final java.util.ArrayList<Uri> uris = new java.util.ArrayList<Uri>();
            ClipData cd = d.getClipData();
            if (cd != null) { for (int i = 0; i < cd.getItemCount(); i++) uris.add(cd.getItemAt(i).getUri()); }
            else if (d.getData() != null) uris.add(d.getData());
            final String kind = pickKind;
            new Thread(new Runnable() { public void run() {
                try {
                    File dir = new File(work, "uploads"); dir.mkdirs(); JSONArray out = new JSONArray();
                    for (Uri u : uris) {
                        File dst = new File(dir, displayName(u)); js("nativeStat('Copying " + dst.getName().replace("'", "") + " ...')");
                        try (InputStream in = getContentResolver().openInputStream(u); OutputStream o = new FileOutputStream(dst)) { copy(in, o); }
                        out.put(dst.getAbsolutePath());
                    }
                    js("onNativePick('" + kind + "'," + out.toString() + ")");
                } catch (final Exception e) { js("nativeStat('Could not read the file')"); toast("Could not read the file: " + e); }
            }}).start();
        } else if (req == REQ_OUT) {
            if (res != RESULT_OK || d == null || d.getData() == null) return;
            outUri = d.getData(); js("onOutChosen(" + JSONObject.quote(displayName(outUri)) + ")");
        } else if (req == REQ_SAVE) {
            if (res != RESULT_OK || d == null || d.getData() == null) return;
            final Uri u = d.getData();
            new Thread(new Runnable() { public void run() {
                try (InputStream in = new FileInputStream(pendingPath); OutputStream o = getContentResolver().openOutputStream(u)) { copy(in, o); js("nativeStat('Saved')"); toast("Saved"); }
                catch (Exception e) { toast("Save failed: " + e); }
            }}).start();
        }
    }

    void writeOut(final String path, final Uri u) {
        new Thread(new Runnable() { public void run() {
            try (InputStream in = new FileInputStream(path); OutputStream o = getContentResolver().openOutputStream(u, "wt")) { copy(in, o); js("nativeStat('Saved')"); toast("Saved"); }
            catch (Exception e) { toast("Save failed: " + e); }
        }}).start();
    }

    static void deleteAll(File f) { File[] k = f.listFiles(); if (k != null) for (File c : k) deleteAll(c); f.delete(); }

    void copyTree(Uri tree, String docId, File dst) throws java.io.IOException {
        Uri kids = DocumentsContract.buildChildDocumentsUriUsingTree(tree, docId);
        try (Cursor c = getContentResolver().query(kids, new String[]{DocumentsContract.Document.COLUMN_DOCUMENT_ID, DocumentsContract.Document.COLUMN_DISPLAY_NAME, DocumentsContract.Document.COLUMN_MIME_TYPE}, null, null, null)) {
            while (c != null && c.moveToNext()) {
                String id = c.getString(0), name = c.getString(1).replace('/', '_'), mime = c.getString(2);
                File f = new File(dst, name);
                if (DocumentsContract.Document.MIME_TYPE_DIR.equals(mime)) { f.mkdirs(); copyTree(tree, id, f); }
                else {
                    js("nativeStat('Copying " + name.replace("'", "") + " ...')");
                    try (InputStream in = getContentResolver().openInputStream(DocumentsContract.buildDocumentUriUsingTree(tree, id)); OutputStream o = new FileOutputStream(f)) { copy(in, o); }
                }
            }
        }
    }

    void toast(final String t) { runOnUiThread(new Runnable() { public void run() { Toast.makeText(MainActivity.this, t, Toast.LENGTH_LONG).show(); } }); }

    static void copy(InputStream in, OutputStream o) throws java.io.IOException { byte[] buf = new byte[1 << 16]; int n; while ((n = in.read(buf)) > 0) o.write(buf, 0, n); }

    @Override public boolean onKeyDown(int code, KeyEvent e) {
        if (code == KeyEvent.KEYCODE_BACK) { moveTaskToBack(true); return true; }          // keep the porting job running in the background
        return super.onKeyDown(code, e);
    }
}
