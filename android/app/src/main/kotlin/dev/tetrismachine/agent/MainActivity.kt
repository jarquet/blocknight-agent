package dev.tetrismachine.agent

import android.app.Activity
import android.content.Intent
import android.os.Bundle
import android.provider.Settings
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Switch
import android.widget.TextView

/** A plain status screen: enable the service, switch the agent on or off, see the stats. */
class MainActivity : Activity() {
    private lateinit var status: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val pad = (16 * resources.displayMetrics.density).toInt()
        val root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(pad, pad, pad, pad) }

        root.addView(TextView(this).apply {
            text = "1. Enable \"Tetris Agent\" under Accessibility.\n" +
                "2. In Block Night: Settings → Controls → Buttons; Free play → Zen, speed 1.\n" +
                "3. Switch Run on, then start a new Zen game. The agent calibrates on the empty board."
        })
        root.addView(Button(this).apply {
            text = "Open accessibility settings"
            setOnClickListener { startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)) }
        })
        @Suppress("DEPRECATION")
        root.addView(Switch(this).apply {
            text = "Run"
            isChecked = Prefs.runEnabled(this@MainActivity)
            setOnCheckedChangeListener { _, on ->
                Prefs.setRunEnabled(this@MainActivity, on)
                AgentService.instance?.let { if (on) it.start() else it.stop() }
                refresh()
            }
        })
        root.addView(Button(this).apply {
            text = "Recalibrate on the next empty board"
            setOnClickListener { Prefs.clearCalibration(this@MainActivity); refresh() }
        })
        status = TextView(this).apply { setTextIsSelectable(true) }
        root.addView(status)
        setContentView(ScrollView(this).apply { addView(root) })
    }

    override fun onResume() {
        super.onResume()
        refresh()
    }

    private fun refresh() {
        val service = if (AgentService.instance != null) "enabled" else "NOT enabled"
        val cal = Prefs.calibration(this)?.let { "cell ${it.cell} px at (${it.wellLeft}, ${it.wellTop})" } ?: "not yet"
        status.text = "Accessibility service: $service\nCalibration: $cal\n\nStats:\n${AppLog(this).statsText()}"
    }
}
