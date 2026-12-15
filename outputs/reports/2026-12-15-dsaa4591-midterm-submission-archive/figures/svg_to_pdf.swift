import AppKit
import WebKit
import PDFKit

class SvgPdfExporter: NSObject, WKNavigationDelegate {
    let webView: WKWebView
    let w: CGFloat
    let h: CGFloat
    let outPdf: String

    init(w: CGFloat, h: CGFloat, outPdf: String) {
        self.w = w
        self.h = h
        self.outPdf = outPdf
        let config = WKWebViewConfiguration()
        self.webView = WKWebView(frame: NSRect(x: 0, y: 0, width: w, height: h), configuration: config)
        super.init()
        self.webView.navigationDelegate = self
    }

    func load(url: URL) {
        webView.loadFileURL(url, allowingReadAccessTo: url.deletingLastPathComponent())
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
            let cfg = WKPDFConfiguration()
            cfg.rect = CGRect(x: 0, y: 0, width: self.w, height: self.h)
            webView.createPDF(configuration: cfg) { result in
                switch result {
                case .failure(let err):
                    fputs("createPDF failed: \(err)\n", stderr)
                    exit(1)
                case .success(let data):
                    do {
                        try data.write(to: URL(fileURLWithPath: self.outPdf))
                        print("SVG_TO_PDF_OK=\(self.outPdf) bytes=\(data.count)")
                        exit(0)
                    } catch {
                        fputs("Write error: \(error)\n", stderr)
                        exit(1)
                    }
                }
            }
        }
    }
}

let args = CommandLine.arguments
guard args.count >= 5 else {
    fputs("Usage: svg_to_pdf <html_path> <width_pt> <height_pt> <out_pdf>\n", stderr)
    exit(1)
}
let app = NSApplication.shared
app.setActivationPolicy(.prohibited)
let exp = SvgPdfExporter(
    w: CGFloat(Double(args[2])!),
    h: CGFloat(Double(args[3])!),
    outPdf: args[4]
)
exp.load(url: URL(fileURLWithPath: args[1]))
app.run()
