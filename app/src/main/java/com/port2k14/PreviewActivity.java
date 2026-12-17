package com.port2k14;

import android.app.Activity;
import android.os.Bundle;
import android.webkit.WebSettings;
import android.webkit.WebView;

/** GPU 3D preview: the viewer page uses WebGL 2 (OpenGL ES 3.0) inside a hardware-accelerated WebView. Drag = rotate, pinch = zoom. */
public class PreviewActivity extends Activity {
    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        WebView w = new WebView(this);
        WebSettings s = w.getSettings(); s.setJavaScriptEnabled(true); s.setAllowFileAccess(true); s.setDomStorageEnabled(true);
        w.setLayerType(android.view.View.LAYER_TYPE_HARDWARE, null);
        setContentView(w);
        w.loadUrl("file://" + getIntent().getStringExtra("html"));
    }
}
