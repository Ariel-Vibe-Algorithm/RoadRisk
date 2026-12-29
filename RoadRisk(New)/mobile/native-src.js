// The bridge between the web app (docs/app/index.html) and the phone, in the installed app only.
// copy-web.mjs bundles this file into www/native.js and loads it before the page's own script;
// on the web there is no window.RRNative and the page uses the browser's location instead.
import { Capacitor, registerPlugin } from "@capacitor/core";
import { App } from "@capacitor/app";
import { Haptics } from "@capacitor/haptics";
import { LocalNotifications } from "@capacitor/local-notifications";

const BackgroundGeolocation = registerPlugin("BackgroundGeolocation");
// On Android the sound belongs to the channel and cannot change later, so "sound off" (the page's gear) uses a
// second channel whose sound is a silent file (with no sound file, Android plays its default sound).
const CHANNEL = "hotspot", QUIET = "hotspot_quiet";
let active = true, nextId = 1, ready = null;
App.addListener("appStateChange", s => { active = s.isActive; window.RRNative.onState?.(active); });
// Android back: the page decides (a "back to the main screen?" dialog); with no page handler, go to the background
App.addListener("backButton", () => { const f = window.RRNative.onBack; f ? f() : App.minimizeApp(); });

// notification permission first (Android 13+ needs it for the "using your location" notification), then the channel
function setup() {
  ready ??= (async () => {
    if ((await LocalNotifications.checkPermissions()).display !== "granted") await LocalNotifications.requestPermissions();
    if (Capacitor.getPlatform() === "android") {
      await LocalNotifications.createChannel({ id: CHANNEL, name: "התראות על מוקדי תאונות", importance: 5, visibility: 1, vibration: true, sound: "hotspot.wav" });
      await LocalNotifications.createChannel({ id: QUIET, name: "התראות על מוקדי תאונות, בלי צליל", importance: 5, visibility: 1, vibration: true, sound: "silence.wav" });
    }
  })().catch(e => console.warn("notifications setup", e));
  return ready;
}

window.RRNative = {
  platform: Capacitor.getPlatform(),
  /** Is the app on the screen? (false while it runs in the background) */
  get active() { return active; },
  /** Location updates in the foreground and the background. Resolves to the watcher id.
      A fix every 5 m (about one a second at 20 km/h and up), with heading and speed: the map matching
      in match.js needs them to tell a highway from a street or a ramp next to it. */
  async watch(onFix, onError) {
    await setup();
    return BackgroundGeolocation.addWatcher(
      { backgroundTitle: "RoadRisk IL פועל בנסיעה", backgroundMessage: "נתריע כשתיכנסו למוקד תאונות. לחצו כדי לחזור לאפליקציה.", requestPermissions: true, stale: false, distanceFilter: 5 },
      (loc, err) => err ? onError(err.code) : onFix(loc.latitude, loc.longitude, loc.accuracy, loc.bearing, loc.speed, loc.time));
  },
  unwatch(id) { return BackgroundGeolocation.removeWatcher({ id }); },
  /** A system notification, shown now, with the channel's sound and vibration: for alerts while the app is in the background.
      isExactNotification must be false: by default the plugin first opens the "Alarms & reminders" settings screen when
      exact alarms are not allowed (the default on new Android), and from the background that screen never opens,
      so the notification was never posted. quiet: no sound (vibration only). */
  async notify(title, body, quiet = false) {
    await setup();
    return LocalNotifications.schedule({ notifications: [{ id: nextId++, title, body, channelId: quiet ? QUIET : CHANNEL, isExactNotification: false }] });
  },
  /** Notification permission as the system reports it now: "granted", "denied" or "prompt". */
  async permission() { return (await LocalNotifications.checkPermissions()).display; },
  /** Called with true/false when the app comes to the screen / goes to the background (set by the page). */
  onState: null,
  onBack: null,
  minimize() { return App.minimizeApp(); },
  vibrate() { return Haptics.vibrate({ duration: 600 }); },
  openSettings() { return BackgroundGeolocation.openSettings(); },
};
