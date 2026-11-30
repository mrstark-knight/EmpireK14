package com.port2k14;

import android.app.Activity;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TableLayout;
import android.widget.TableRow;
import android.widget.TextView;
import android.widget.Toast;
import com.chaquo.python.PyObject;
import com.chaquo.python.Python;
import com.chaquo.python.android.AndroidPlatform;
import java.io.File;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.List;
import org.json.JSONArray;

/** Pick a 2K26 mod, tick which meshes go to the ring attire / entrance attire (or both), port, save each .pac. */
public class MainActivity extends Activity {
    static final int PICK = 1, SAVE = 2;
    TextView log, modName; Button pick, go; File modFile, outFile; PyObject mod;
    TableLayout table; List<String> names = new ArrayList<>(); List<CheckBox> ringBoxes = new ArrayList<>(), entBoxes = new ArrayList<>();
    List<String[]> queue = new ArrayList<>();            // {name, csv}
    String current;
    Handler ui = new Handler(Looper.getMainLooper());

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        if (!Python.isStarted()) Python.start(new AndroidPlatform(this));
        mod = Python.getInstance().getModule("android_main");
        LinearLayout root = new LinearLayout(this); root.setOrientation(LinearLayout.VERTICAL); root.setPadding(32, 48, 32, 32);
        TextView t = new TextView(this); t.setText("2K26 → WWE 2K14 (Xbox 360) Porter\nBase: Cody Rhodes pack (bundled)"); t.setTextSize(18); root.addView(t);
        pick = new Button(this); pick.setText("1. Choose 2K26 mod (.zip)"); root.addView(pick);
        modName = new TextView(this); root.addView(modName);
        table = new TableLayout(this); ScrollView tv = new ScrollView(this); tv.addView(table);
        root.addView(tv, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));
        go = new Button(this); go.setText("2. PORT selected"); go.setEnabled(false); root.addView(go);
        log = new TextView(this); log.setTextSize(11); log.setTypeface(android.graphics.Typeface.MONOSPACE);
        ScrollView sv = new ScrollView(this); sv.addView(log); root.addView(sv, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));
        setContentView(root);
        pick.setOnClickListener(v -> { Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT); i.addCategory(Intent.CATEGORY_OPENABLE); i.setType("*/*"); startActivityForResult(i, PICK); });
        go.setOnClickListener(v -> start());
    }

    void showMeshes(String json) throws Exception {
        table.removeAllViews(); names.clear(); ringBoxes.clear(); entBoxes.clear();
        TableRow h = new TableRow(this); for (String s : new String[]{"Mesh", "Tris", "Ring", "Entrance"}) { TextView x = new TextView(this); x.setText(s); x.setPadding(8, 4, 8, 4); h.addView(x); } table.addView(h);
        JSONArray a = new JSONArray(json);
        for (int i = 0; i < a.length(); i++) {
            JSONArray m = a.getJSONArray(i); TableRow r = new TableRow(this);
            TextView n = new TextView(this); n.setText(m.getString(0) + " (" + m.getString(1) + ")"); n.setPadding(8, 4, 8, 4); r.addView(n);
            TextView tr = new TextView(this); tr.setText(String.valueOf(m.getInt(2))); tr.setPadding(8, 4, 8, 4); r.addView(tr);
            CheckBox c1 = new CheckBox(this), c2 = new CheckBox(this); c1.setChecked(true); c2.setChecked(true); r.addView(c1); r.addView(c2);
            table.addView(r); names.add(m.getString(0)); ringBoxes.add(c1); entBoxes.add(c2);
        }
    }

    String csv(List<CheckBox> boxes) { StringBuilder sb = new StringBuilder(); for (int i = 0; i < boxes.size(); i++) if (boxes.get(i).isChecked()) sb.append(sb.length() > 0 ? "," : "").append(names.get(i)); return sb.toString(); }

    void start() {
        queue.clear(); String r = csv(ringBoxes), e = csv(entBoxes);
        if (!r.isEmpty()) queue.add(new String[]{"ring", r}); if (!e.isEmpty()) queue.add(new String[]{"entrance", e});
        if (queue.isEmpty()) { Toast.makeText(this, "Tick at least one mesh", Toast.LENGTH_LONG).show(); return; }
        go.setEnabled(false); pick.setEnabled(false); log.setText(""); next();
    }

    void next() {
        if (queue.isEmpty()) { pick.setEnabled(true); go.setEnabled(true); return; }
        String[] q = queue.remove(0); current = q[0];
        outFile = new File(getCacheDir(), current + ".pac");
        log.append("\n--- " + current + " attire ---\n");
        mod.callAttr("start", outFile.getAbsolutePath(), q[1]);
        ui.post(new Runnable() { public void run() {
            log.setText(mod.callAttr("get_log").toString());
            if (mod.callAttr("is_done").toBoolean()) {
                if (mod.callAttr("is_ok").toBoolean()) {
                    Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT); i.addCategory(Intent.CATEGORY_OPENABLE); i.setType("application/octet-stream"); i.putExtra(Intent.EXTRA_TITLE, current + "_attire_2K14.pac");
                    startActivityForResult(i, SAVE);
                } else { queue.clear(); pick.setEnabled(true); go.setEnabled(true); }
            } else ui.postDelayed(this, 700);
        }});
    }

    @Override protected void onActivityResult(int req, int res, Intent d) {
        if (req == SAVE && (res != RESULT_OK || d == null || d.getData() == null)) { next(); return; }       // user skipped saving this one
        if (res != RESULT_OK || d == null || d.getData() == null) return;
        Uri u = d.getData();
        try {
            if (req == PICK) {
                modFile = new File(getCacheDir(), "mod.zip");
                try (InputStream in = getContentResolver().openInputStream(u); OutputStream o = new java.io.FileOutputStream(modFile)) { copy(in, o); }
                modName.setText("Mod: " + u.getLastPathSegment()); go.setEnabled(false); log.setText("reading mod ...");
                new Thread(() -> {
                    try { final String json = mod.callAttr("prepare", modFile.getAbsolutePath()).toString(); ui.post(() -> { try { showMeshes(json); go.setEnabled(true); log.setText(""); } catch (Exception e) { log.append("\n" + e); } }); }
                    catch (Exception e) { ui.post(() -> log.append("\n" + e)); }
                }).start();
            } else if (req == SAVE) {
                try (InputStream in = new java.io.FileInputStream(outFile); OutputStream o = getContentResolver().openOutputStream(u)) { copy(in, o); }
                Toast.makeText(this, "Saved " + current, Toast.LENGTH_SHORT).show(); next();
            }
        } catch (Exception e) { log.append("\n" + e); }
    }

    static void copy(InputStream in, OutputStream o) throws java.io.IOException { byte[] buf = new byte[1 << 16]; int n; while ((n = in.read(buf)) > 0) o.write(buf, 0, n); }
}
