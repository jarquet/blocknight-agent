package dev.blocknightagent.agent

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
        // The "playing" notification (with its Stop buttons) only shows once this is granted (Android 13+).
        if (checkSelfPermission(android.Manifest.permission.POST_NOTIFICATIONS) != android.content.pm.PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(android.Manifest.permission.POST_NOTIFICATIONS), 1)
        }
        val pad = (16 * resources.displayMetrics.density).toInt()
        val root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(pad, pad, pad, pad) }

        root.addView(TextView(this).apply {
            text = "1. Enable \"Block Night Agent\" under Accessibility.\n" +
                "2. In Block Night: Settings → Controls → Buttons; Free play → Marathon or Zen.\n" +
                "3. Switch Run on, then start a game. Marathon is fastest and safest in Block Night API.\n\n" +
                "To stop: tap Stop on the \"Block Night Agent is playing\" notification, or switch Run off here. " +
                "You can also just leave the game, or pause it: the agent waits and never brings the game back by itself."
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
                if (on && AgentService.instance == null) android.widget.Toast.makeText(this@MainActivity,
                    "Turn on the Block Night Agent accessibility service too", android.widget.Toast.LENGTH_LONG).show()
                Prefs.setRunEnabled(this@MainActivity, on)
                AgentService.instance?.let { if (on) it.start() else it.stop() }
                refresh()
            }
        })
        // The trained model to play (ModelStore). Claude Code can switch it too: tools/phone_model.py use <name>.
        val store = ModelStore(this)
        val models = store.list()
        root.addView(TextView(this).apply { text = "Model" })
        root.addView(android.widget.Spinner(this).apply {
            adapter = android.widget.ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item,
                models.map { ModelStore.describe(it.spec) + if (it.bundled) "" else " · installed" })
            setSelection(models.indexOfFirst { it.spec.name == store.activeName() }.coerceAtLeast(0))
            onItemSelectedListener = object : android.widget.AdapterView.OnItemSelectedListener {
                override fun onItemSelected(p: android.widget.AdapterView<*>?, v: android.view.View?, pos: Int, id: Long) {
                    val name = models[pos].spec.name
                    if (name != store.activeName()) { store.setActive(name); refresh() }
                }
                override fun onNothingSelected(p: android.widget.AdapterView<*>?) {}
            }
        })
        @Suppress("DEPRECATION")
        root.addView(Switch(this).apply {
            text = "Start a new game after a loss"
            isChecked = Prefs.playAgain(this@MainActivity)
            setOnCheckedChangeListener { _, on -> Prefs.setPlayAgain(this@MainActivity, on) }
        })
        root.addView(Button(this).apply {
            text = "Fast mode: allow screen recording"
            setOnClickListener {
                val mpm = getSystemService(android.media.projection.MediaProjectionManager::class.java)
                @Suppress("DEPRECATION")
                startActivityForResult(mpm.createScreenCaptureIntent(), REQUEST_RECORD)
            }
        })
        root.addView(TextView(this).apply {
            text = "Fast mode reads the screen ~60 times a second instead of 3. Choose \"Entire screen\" when asked. " +
                "Android asks again each time the agent starts, and shows its recording icon while it runs."
        })
        root.addView(Button(this).apply {
            text = "Recalibrate on the next empty board"
            setOnClickListener { Prefs.clearCalibration(this@MainActivity); refresh() }
        })
        status = TextView(this).apply { setTextIsSelectable(true); textSize = 16f }
        root.addView(status, 0)  // status first: is the service on, is fast mode on
        setContentView(ScrollView(this).apply { addView(root) })
    }

    @Deprecated("Activity result API kept simple: no AndroidX in this app")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        @Suppress("DEPRECATION")
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != REQUEST_RECORD) return
        val service = AgentService.instance
        val msg = when {
            resultCode != RESULT_OK || data == null -> "Screen recording was not allowed"
            service == null -> "Turn on the Block Night Agent accessibility service first"
            !service.isRunning -> "Switch Run on first"
            else -> { service.startRecording(resultCode, data); if (service.liveFrames) "Fast mode is on" else "Fast mode could not start" }
        }
        android.widget.Toast.makeText(this, msg, android.widget.Toast.LENGTH_LONG).show()
        refresh()
    }

    override fun onResume() {
        super.onResume()
        refresh()
    }

    private fun refresh() {
        val service = if (AgentService.instance != null) "enabled" else "NOT enabled"
        val cal = Prefs.calibration(this)?.let { "cell ${it.cell} px at (${it.wellLeft}, ${it.wellTop})" } ?: "not yet"
        val fast = if (AgentService.instance?.liveFrames == true) "on (screen recording)" else "off (screenshots)"
        val log = AppLog(this)
        status.text = "Top 10 games\n${log.highScoresText()}\n\n" +
            "Model: ${ModelStore(this).activeName()}\n" +
            "Fast mode: $fast\nAccessibility service: $service\nCalibration: $cal\n\nStats:\n${log.statsText()}"
    }

    companion object {
        private const val REQUEST_RECORD = 7
    }
}
