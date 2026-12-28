// Menu bar button for the wake-word listener (server/jarvie/listener.py).
// Click: on/off. Right-click or Control-click: menu. Build and install with build.sh.
import AVFoundation
import AppKit
import ServiceManagement

@MainActor
final class Menu: NSObject, NSApplicationDelegate {
    private let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
    private var listener: Process?
    private var state = "off"  // or the last word the listener printed

    private var wanted: Bool {  // saved, so it survives a restart
        get { UserDefaults.standard.bool(forKey: "listening") }
        set { UserDefaults.standard.set(newValue, forKey: "listening") }
    }

    func applicationDidFinishLaunching(_: Notification) {
        item.button?.target = self
        item.button?.action = #selector(clicked)
        item.button?.sendAction(on: [.leftMouseUp, .rightMouseUp])
        if wanted { start() }
        show()
    }

    func applicationWillTerminate(_: Notification) { listener?.terminate() }

    @objc private func clicked() {
        let event = NSApp.currentEvent
        if event?.type == .rightMouseUp || event?.modifierFlags.contains(.control) == true {
            openMenu()
        } else {
            toggle()
        }
    }

    @objc private func toggle() {
        wanted.toggle()
        // terminate() only asks: a conversation in progress finishes first.
        if wanted { start() } else { listener?.terminate() }
        show()
    }

    private func start() {
        guard listener == nil else { return }  // still finishing: `ended` starts it again
        // Ask first: a denied microphone gives Python silence instead of an error.
        AVCaptureDevice.requestAccess(for: .audio) { allowed in
            Task { @MainActor in self.launch(allowed: allowed) }
        }
    }

    private func launch(allowed: Bool) {
        guard wanted, listener == nil else { return }
        guard allowed else {
            state = "denied"
            return show()
        }
        let info = Bundle.main.infoDictionary!
        let server = info["JarvieServer"] as! String
        let process = Process()
        process.executableURL = URL(fileURLWithPath: server + "/.venv/bin/python")
        process.arguments = ["-m", "jarvie.listener"]
        process.currentDirectoryURL = URL(fileURLWithPath: server)
        // Apps get a minimal PATH; the bot's background worker needs yours to find claude and codex.
        process.environment = ProcessInfo.processInfo.environment.merging(
            ["PATH": info["JarviePath"] as! String]) { $1 }
        process.standardError = FileHandle.nullDevice  // it keeps its own log file
        let output = Pipe()
        process.standardOutput = output
        output.fileHandleForReading.readabilityHandler = { handle in
            let data = handle.availableData
            if data.isEmpty { handle.readabilityHandler = nil }
            guard let word = String(decoding: data, as: UTF8.self).split(separator: "\n").last
            else { return }
            let state = String(word)
            Task { @MainActor in
                self.state = state
                self.show()
            }
        }
        process.terminationHandler = { _ in Task { @MainActor in self.ended() } }
        state = "starting"
        do {
            try process.run()
            listener = process
        } catch {
            state = "failed"
        }
        show()
    }

    private func ended() {
        listener = nil
        if state != "silent" { state = "failed" }
        show()
        // Still switched on: it crashed, lost the microphone, or was switched off and on again.
        if wanted {
            DispatchQueue.main.asyncAfter(deadline: .now() + 5) { if self.wanted { self.start() } }
        }
    }

    private var look: (symbol: String, text: String) {
        if !wanted {
            return listener == nil
                ? ("mic.slash", "Off") : ("mic.slash", "Off after this conversation")
        }
        switch state {
        case "listening", "checking": return ("mic.fill", "Listening for “Jarvie, wake up”")
        case "talking": return ("bubble.left.fill", "In a conversation")
        case "denied": return ("exclamationmark.triangle", "Microphone access is off for Jarvie")
        case "silent": return ("exclamationmark.triangle", "No sound from the microphone, retrying")
        case "failed": return ("exclamationmark.triangle", "The listener stopped, retrying (see log)")
        default: return ("mic", "Starting…")
        }
    }

    private func show() {
        item.button?.image = NSImage(systemSymbolName: look.symbol, accessibilityDescription: look.text)
        item.button?.toolTip = "Jarvie: \(look.text)"
    }

    private func openMenu() {
        let menu = NSMenu()
        menu.addItem(withTitle: look.text, action: nil, keyEquivalent: "")
        menu.addItem(.separator())
        add(to: menu, "Listen", #selector(toggle), on: wanted)
        add(to: menu, "Open at Login", #selector(toggleLogin), on: SMAppService.mainApp.status == .enabled)
        add(to: menu, "Show Log", #selector(showLog))
        if state == "denied" { add(to: menu, "Microphone Settings…", #selector(microphoneSettings)) }
        menu.addItem(.separator())
        menu.addItem(withTitle: "Quit", action: #selector(NSApplication.terminate), keyEquivalent: "q")
        // Attach only while open, so a plain click keeps switching.
        item.menu = menu
        item.button?.performClick(nil)
        item.menu = nil
    }

    private func add(to menu: NSMenu, _ title: String, _ action: Selector, on: Bool = false) {
        let entry = menu.addItem(withTitle: title, action: action, keyEquivalent: "")
        entry.target = self
        entry.state = on ? .on : .off
    }

    @objc private func toggleLogin() {
        do {
            if SMAppService.mainApp.status == .enabled {
                try SMAppService.mainApp.unregister()
            } else {
                try SMAppService.mainApp.register()
            }
        } catch {
            NSAlert(error: error).runModal()
        }
    }

    @objc private func showLog() {
        NSWorkspace.shared.open(
            FileManager.default.homeDirectoryForCurrentUser
                .appendingPathComponent("jarvie-data/logs/listener.log"))
    }

    @objc private func microphoneSettings() {
        NSWorkspace.shared.open(
            URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")!)
    }
}

MainActor.assumeIsolated {
    let menu = Menu()
    NSApplication.shared.delegate = menu  // weak: `menu` stays alive because run() doesn't return
    NSApplication.shared.run()
}
