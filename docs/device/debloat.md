# S22 debloat

Device: Galaxy S22 (SM-S901U, Verizon firmware, Android 14). Packages are removed for user 0 only with
`adb shell pm uninstall --user 0 <pkg>`. The APKs stay on the system partition, so every removal is reversible:

```
adb shell cmd package install-existing <pkg>
```

A factory reset also restores everything.

Status: **Applied 2026-12-13.** All 98 packages below returned `Success`. Before removing, the default SMS app was set to Samsung Messages and the default browser to Firefox.

To restore everything:

```
grep -oE '^\| [a-zA-Z][a-zA-Z0-9_.]+\.[a-zA-Z0-9_.]+ \|' docs/device/debloat.md | sed 's/^| //; s/ |$//' | while read p; do adb shell cmd package install-existing "$p" </dev/null; done
```

## Deliberately kept

Block Night, F-Droid, Firefox, adb/shell, every accessibility package (TalkBack, Voice Access, Live Transcribe,
Samsung accessibility), Google TTS and Samsung TTS, System UI, One UI Home, Samsung Keyboard, Settings, Phone,
Contacts, Samsung Messages, telephony/IMS, package installer, permission controller, WebView, Google Play
Services, Google Services Framework, Play Store, mainline modules, Knox core, Camera, Gallery, My Files, Clock,
screenshot capture, Game Driver, DeX framework.

## Removed

### Google apps
| Package | What it is |
|---|---|
| com.android.chrome | Chrome (Firefox becomes default browser) |
| com.google.android.apps.maps | Maps |
| com.google.android.apps.messaging | Google Messages (Samsung Messages becomes default SMS) |
| com.google.android.apps.tachyon | Meet |
| com.google.android.gm | Gmail |
| com.google.android.youtube | YouTube |
| com.google.android.googlequicksearchbox | Google app / Assistant |
| com.android.hotwordenrollment.okgoogle | "Ok Google" enrollment |
| com.android.hotwordenrollment.xgoogle | "Ok Google" enrollment |
| com.google.android.projection.gearhead | Android Auto |
| com.google.ar.core | ARCore |
| com.google.android.apps.restore | Data restore tool |
| com.google.android.feedback | Feedback |
| com.google.android.gms.location.history | Location history |
| com.google.android.gms.supervision | Family Link supervision |
| com.google.android.apps.turbo | Device Health Services |
| com.google.android.as | Android System Intelligence |
| com.google.android.partnersetup | Partner setup |
| com.google.android.printservice.recommendation | Print service recommender |
| com.google.android.syncadapters.calendar | Google Calendar sync (no account) |
| com.sec.android.app.chromecustomizations | Samsung's Chrome overlay |

### Samsung: Bixby and assistants
| Package | What it is |
|---|---|
| com.samsung.android.bixby.agent | Bixby Voice |
| com.samsung.android.bixby.wakeup | Bixby wake word |
| com.samsung.android.bixbyvision.framework | Bixby Vision |
| com.samsung.android.app.settings.bixby | Bixby settings |
| com.samsung.android.visionintelligence | Bixby Vision |
| com.samsung.android.svoiceime | Samsung voice input |
| com.samsung.android.app.spage | Samsung Free |
| com.samsung.android.smartsuggestions | Smart suggestions |
| com.samsung.android.rubin.app | Customization Service |

### Samsung: account, cloud, store, payments
| Package | What it is |
|---|---|
| com.osp.app.signin | Samsung account |
| com.samsung.android.scloud | Samsung Cloud |
| com.samsung.android.mobileservice | Samsung Experience Service |
| com.samsung.android.fmm | Find My Mobile |
| com.sec.android.app.samsungapps | Galaxy Store |
| com.samsung.android.themestore | Galaxy Themes store |
| com.sec.android.app.billing | Samsung checkout |
| com.samsung.android.samsungpass | Samsung Pass |
| com.samsung.android.samsungpassautofill | Samsung Pass autofill |
| com.samsung.android.spayfw | Samsung Pay framework |
| com.samsung.android.carkey | Digital car key |
| com.samsung.android.dkey | Digital key |
| com.samsung.android.coldwalletservice | Blockchain Keystore |
| com.sec.spp.push | Samsung push service |
| com.sec.android.diagmonagent | Diagnostics/telemetry agent |

### Samsung: apps
| Package | What it is |
|---|---|
| com.sec.android.app.sbrowser | Samsung Internet |
| com.samsung.android.calendar | Samsung Calendar |
| com.samsung.android.app.reminder | Reminder |
| com.samsung.android.app.routines | Modes and Routines |
| com.samsung.android.forest | Digital Wellbeing |
| com.samsung.android.app.parentalcare | Parental controls |
| com.samsung.knox.securefolder | Secure Folder |
| com.sec.android.easyMover | Smart Switch |
| com.sec.android.easyMover.Agent | Smart Switch agent |
| com.samsung.android.smartswitchassistant | Smart Switch assistant |
| com.samsung.android.app.watchmanagerstub | Galaxy Wearable stub |
| com.samsung.android.app.sharelive | Quick Share |
| com.samsung.android.aircommandmanager | S Pen Air command (no pen on S22) |
| com.diotek.sec.lookup.dictionary | Dictionary |
| com.samsung.android.ipsgeofence | Geofence service |
| com.samsung.android.beaconmanager | Beacon manager |

### Samsung: games (Game Launcher, Game Booster, Game Optimizing Service throttling)
| Package | What it is |
|---|---|
| com.samsung.android.game.gamehome | Game Launcher |
| com.samsung.android.game.gametools | Game Booster |
| com.samsung.android.game.gos | Game Optimizing Service |

### Samsung: AR, stickers, photo/video extras
| Package | What it is |
|---|---|
| com.samsung.android.arzone | AR Zone |
| com.samsung.android.aremoji | AR Emoji |
| com.samsung.android.aremojieditor | AR Emoji editor |
| com.samsung.android.ardrawing | AR Doodle |
| com.samsung.android.app.camera.sticker.facearavatar.preload | AR stickers |
| com.sec.android.mimage.avatarstickers | Avatar stickers |
| com.samsung.android.stickercenter | Sticker center |
| com.sec.android.mimage.photoretouching | Photo editor |
| com.samsung.android.photoremasterservice | Photo remaster |
| com.samsung.android.app.dofviewer | Live focus viewer |
| com.sec.android.app.vepreload | Video editor |
| com.sec.android.app.ve.vebgm | Video editor music |
| com.samsung.app.newtrim | Video trimmer |
| com.samsung.android.video | Samsung Video player |
| com.samsung.storyservice | Gallery stories |

### Samsung: Edge panels and widgets
| Package | What it is |
|---|---|
| com.samsung.android.app.appsedge | Apps edge |
| com.samsung.android.app.taskedge | Tasks edge |
| com.samsung.android.app.clipboardedge | Clipboard edge |
| com.samsung.android.service.peoplestripe | People edge |
| com.sec.android.widgetapp.easymodecontactswidget | Easy-mode contacts widget |
| com.samsung.android.widget.pictureframe | Picture frame widget |

### Verizon and preinstalled third-party
| Package | What it is |
|---|---|
| com.microsoft.skydrive | OneDrive |
| com.microsoft.appmanager | Link to Windows |
| com.LogiaGroup.LogiaDeck | Verizon "Discover" feed |
| com.customermobile.preload.vzw | Verizon preload |
| com.vcast.mediamanager | Verizon Cloud |
| com.verizon.messaging.vzmsgs | Verizon Message+ |
| com.vzw.hss.myverizon | My Verizon |
| com.verizon.onetalk.dialer | One Talk |
| com.securityandprivacy.android.verizon.vms | Digital Secure |
| com.verizon.llkagent | Verizon diagnostics agent |
| com.verizon.mips.services | Verizon services |
| com.vzw.ecid | Call Filter |
| com.hiya.star | Hiya caller ID |
