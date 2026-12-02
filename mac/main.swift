import AppKit
import Foundation

final class BenchmarkApp: NSObject, NSApplicationDelegate {
    var window: NSWindow!
    let model = NSTextField(labelWithString:"No model folder selected")
    let wav = NSTextField(labelWithString:"No WAV selected")
    let schedule = NSPopUpButton()
    let hardware = NSPopUpButton()
    let lifecycle = NSPopUpButton()
    let threads = NSPopUpButton()
    let quiet = NSButton(checkboxWithTitle:"Disable idle CPU thread spinning",target:nil,action:nil)
    let resident = NSButton(checkboxWithTitle:"Resident A/B/A (3 utterances, shorter middle input)",target:nil,action:nil)
    let trace = NSButton(checkboxWithTitle:"Trace ORT provider execution (diagnostic; slower)",target:nil,action:nil)
    var mlxEnabled: Bool { Bundle.main.object(forInfoDictionaryKey:"SeamlessMLXEnabled") as? Bool == true }
    let output = NSTextView()
    let run = NSButton(title:"Run WAV RTF benchmark",target:nil,action:nil)
    let cancel = NSButton(title:"Cancel",target:nil,action:nil)
    let copy = NSButton(title:"Copy report",target:nil,action:nil)
    let reveal = NSButton(title:"Open result folder",target:nil,action:nil)
    var modelURL: URL?, wavURL: URL?, resultURL: URL?, logURL: URL?
    var process: Process?, timer: Timer?, logHandle: FileHandle?

    func button(_ title:String,_ action:Selector)->NSButton {
        let b=NSButton(title:title,target:self,action:action); return b
    }
    func row(_ views:[NSView])->NSStackView {
        let s=NSStackView(views:views);s.orientation = .horizontal;s.alignment = .centerY;s.spacing=10;return s
    }
    func applicationDidFinishLaunching(_ n:Notification) {
        window=NSWindow(contentRect:NSRect(x:0,y:0,width:900,height:700),styleMask:[.titled,.closable,.miniaturizable,.resizable],backing:.buffered,defer:false)
        window.title="SeamlessStreaming — Mac WAV Benchmark"
        let panel=NSStackView();panel.orientation = .vertical;panel.alignment = .leading;panel.spacing=10
        panel.edgeInsets=NSEdgeInsets(top:16,left:16,bottom:16,right:16)
        panel.translatesAutoresizingMaskIntoConstraints=false
        let heading=NSTextField(labelWithString:"Offline speech-to-speech translation · Apple Silicon")
        heading.font=NSFont.boldSystemFont(ofSize:19)
        panel.addArrangedSubview(heading)
        model.lineBreakMode = .byTruncatingMiddle;wav.lineBreakMode = .byTruncatingMiddle
        panel.addArrangedSubview(row([button("Select extracted model folder…",#selector(pickModel)),model]))
        panel.addArrangedSubview(row([button("Select WAV…",#selector(pickWav)),wav]))
        schedule.addItems(withTitles:["One pass: EOF only (not streaming)","0.64 s prefix replay (not live)","2.56 s prefix replay (not live)"])
        if mlxEnabled {
            window.title="SeamlessStreaming — MLX experimental WAV benchmark"
            hardware.addItems(withTitles:["CPU only (reference)","MLX source projections + text decoder (experimental)"])
        } else {
            hardware.addItems(withTitles:["CPU only (reference)","Core ML encoder: ALL (experimental)","Core ML encoder: CPU + GPU","Core ML encoder: CPU + Neural Engine"])
        }
        lifecycle.addItems(withTitles:["Persistent sessions (speed)","Staged sessions (EOF only)"])
        threads.addItems(withTitles:["1","2","3","4","5","6","7","8"]);threads.selectItem(at:3)
        panel.addArrangedSubview(row([NSTextField(labelWithString:"Schedule"),schedule]))
        panel.addArrangedSubview(row([NSTextField(labelWithString:"Hardware"),hardware]))
        panel.addArrangedSubview(row([NSTextField(labelWithString:"Lifecycle"),lifecycle,NSTextField(labelWithString:"CPU threads"),threads]))
        panel.addArrangedSubview(quiet);panel.addArrangedSubview(trace)
        if mlxEnabled {panel.addArrangedSubview(resident)}
        for (b,a) in [(run,#selector(start)),(cancel,#selector(stop)),(copy,#selector(copyReport)),(reveal,#selector(openFolder))] {b.target=self;b.action=a}
        cancel.isEnabled=false;reveal.isEnabled=false
        panel.addArrangedSubview(row([run,cancel,copy,reveal]))
        let scroll=NSScrollView();scroll.hasVerticalScroller=true;scroll.borderType = .bezelBorder
        output.isEditable=false;output.font=NSFont.monospacedSystemFont(ofSize:11,weight:.regular)
        output.isVerticallyResizable=true;output.autoresizingMask=[.width]
        output.textContainer?.widthTracksTextView=true
        output.string="Choose the original projected FP16 model folder (containing sha256.json), then a 16 kHz mono PCM WAV. No network is used."
        scroll.documentView=output
        panel.addArrangedSubview(scroll)
        guard let content=window.contentView else{return}
        content.addSubview(panel)
        NSLayoutConstraint.activate([panel.leadingAnchor.constraint(equalTo:content.leadingAnchor),
            panel.trailingAnchor.constraint(equalTo:content.trailingAnchor),
            panel.topAnchor.constraint(equalTo:content.topAnchor),panel.bottomAnchor.constraint(equalTo:content.bottomAnchor),
            scroll.widthAnchor.constraint(equalTo:panel.widthAnchor,constant:-32),scroll.heightAnchor.constraint(greaterThanOrEqualToConstant:200)])
        window.center();window.makeKeyAndOrderFront(nil);NSApp.activate(ignoringOtherApps:true)
    }
    @objc func pickModel() {
        let p=NSOpenPanel();p.canChooseDirectories=true;p.canChooseFiles=false;p.allowsMultipleSelection=false
        if p.runModal() == .OK,let u=p.url {modelURL=u;model.stringValue=u.path}
    }
    @objc func pickWav() {
        let p=NSOpenPanel();p.canChooseDirectories=false;p.canChooseFiles=true;p.allowsMultipleSelection=false
        if p.runModal() == .OK,let u=p.url {wavURL=u;wav.stringValue=u.path}
    }
    @objc func start() {
        guard process==nil,let m=modelURL,let w=wavURL else {output.string="Select both model folder and WAV first.";return}
        let sch=[0,64,256][schedule.indexOfSelectedItem]
        let staged=lifecycle.indexOfSelectedItem==1
        let mlx = mlxEnabled && hardware.indexOfSelectedItem == 1
        let repeatResident = mlxEnabled && resident.state == .on
        if repeatResident && (staged || sch != 0 || trace.state == .on) {output.string="Resident A/B/A requires EOF-only, persistent sessions and tracing unchecked.";return}
        if mlx && staged {output.string="MLX test requires persistent sessions.";return}
        if staged && (sch != 0 || trace.state == .on) {output.string="Staged mode requires EOF-only and tracing unchecked.";return}
        do {
            let root=FileManager.default.urls(for:.applicationSupportDirectory,in:.userDomainMask)[0].appendingPathComponent("SeamlessMacBenchmark",isDirectory:true)
            let result=root.appendingPathComponent(UUID().uuidString,isDirectory:true)
            try FileManager.default.createDirectory(at:result,withIntermediateDirectories:true)
            resultURL=result;reveal.isEnabled=true
            let log=result.appendingPathComponent("console.txt");logURL=log
            FileManager.default.createFile(atPath:log.path,contents:nil)
            let handle=try FileHandle(forWritingTo:log);logHandle=handle
            let p=Process()
            p.executableURL=Bundle.main.resourceURL!.appendingPathComponent("engine/seamless-benchmark")
            var args=["--model",m.path,"--wav",w.path,"--output",result.path,"--schedule",String(sch),
                      "--threads",threads.titleOfSelectedItem ?? "4","--lifecycle",staged ? "staged":"persistent",
                      "--provider",hardware.indexOfSelectedItem==0 ? "cpu":(mlx ? "mlx-text":"coreml-encoder"),
                      "--compute-units",mlxEnabled ? "ALL":["ALL","ALL","CPUAndGPU","CPUAndNeuralEngine"][hardware.indexOfSelectedItem]]
            if quiet.state == .on {args.append("--quiet")};if trace.state == .on {
                args.append("--trace")
                if mlx {args += ["--trace-models","decoder.source-projections.onnx,decoder.cached-step.onnx","--trace-first-calls","2"]}
            }
            if repeatResident {args.append("--resident-aba")}
            p.arguments=args;p.standardOutput=handle;p.standardError=handle
            p.terminationHandler={ [weak self] finished in
                DispatchQueue.main.async {
                    guard let self=self else{return}
                    self.timer?.invalidate();self.timer=nil
                    try? self.logHandle?.close();self.logHandle=nil
                    self.refreshLog()
                    self.output.string += "\nProcess exit: \(finished.terminationStatus)\nResults: \(result.path)"
                    self.process=nil;self.run.isEnabled=true;self.cancel.isEnabled=false
                }
            }
            try p.run();process=p;run.isEnabled=false;cancel.isEnabled=true
            output.string=repeatResident ? "Running resident A/B/A benchmark…" : "Running one benchmark…"
            timer=Timer.scheduledTimer(withTimeInterval:1,repeats:true){[weak self] _ in self?.refreshLog()}
        } catch {try? logHandle?.close();logHandle=nil;output.string="Cannot start: \(error)"}
    }
    func refreshLog() {
        guard let log=logURL,let h=try? FileHandle(forReadingFrom:log) else{return}
        defer{try? h.close()}
        if let end=try? h.seekToEnd(),end>2_000_000 {try? h.seek(toOffset:end-2_000_000)} else {try? h.seek(toOffset:0)}
        if let data=try? h.readToEnd() {output.string=String(decoding:data,as:UTF8.self)}
        output.scrollToEndOfDocument(nil)
    }
    @objc func stop(){process?.terminate()}
    @objc func copyReport(){
        let pb=NSPasteboard.general;pb.clearContents()
        if let dir=resultURL,let text=try? String(contentsOf:dir.appendingPathComponent("report.json"),encoding:.utf8){pb.setString(text,forType:.string)}
        else{pb.setString(output.string,forType:.string)}
    }
    @objc func openFolder(){if let u=resultURL{NSWorkspace.shared.open(u)}}
    func applicationShouldTerminateAfterLastWindowClosed(_ sender:NSApplication)->Bool {true}
    func applicationWillTerminate(_ notification:Notification){process?.terminate()}
}

let app=NSApplication.shared
let delegate=BenchmarkApp()
app.delegate=delegate
app.setActivationPolicy(.regular)
app.run()
