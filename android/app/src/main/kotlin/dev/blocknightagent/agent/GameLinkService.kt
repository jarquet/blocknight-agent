package dev.blocknightagent.agent

import android.app.Service
import android.content.Intent
import android.os.Binder
import android.os.IBinder

/**
 * Does nothing itself: the API build of the game binds to it while this agent is connected. Without that,
 * Samsung schedules this app as background work on the four small cores (cpuset "moderate"), which
 * throttling slows the most; bound by the app on screen, it is scheduled with the game (ADR 0012).
 */
class GameLinkService : Service() {
    private val binder = Binder()
    override fun onBind(intent: Intent?): IBinder = binder
}
