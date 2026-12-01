import AppKit

public enum StatusIcon {
    private static let amberColor = NSColor(calibratedRed: 0.96, green: 0.62, blue: 0.04, alpha: 1.0)

    public static func makeImage(for phase: ServicePhase) -> NSImage {
        let size = NSSize(width: 18, height: 18)
        let image = NSImage(size: size, flipped: false) { _ in
            guard let ctx = NSGraphicsContext.current?.cgContext else {
                return false
            }

            let isDimmed: Bool
            let dotColor: NSColor?

            switch phase {
            case .running, .externalRunning:
                isDimmed = false
                dotColor = amberColor
            case .loading, .starting, .pausing:
                isDimmed = (phase == .pausing)
                dotColor = NSColor.systemGray
            case .stopping, .error:
                isDimmed = false
                dotColor = NSColor.systemRed
            case .paused:
                isDimmed = true
                dotColor = nil
            }

            let inkColor = NSColor.labelColor.withAlphaComponent(isDimmed ? 0.42 : 1.0)
            let center = CGPoint(x: 9.0, y: 9.0)
            let radius: CGFloat = 6.75

            // Pointy-top hexagon matching Hivengine's mark.
            let hexPath = CGMutablePath()
            for i in 0..<6 {
                let angle = CGFloat.pi / 2.0 + CGFloat(i) * (CGFloat.pi / 3.0)
                let pt = CGPoint(
                    x: center.x + radius * cos(angle),
                    y: center.y + radius * sin(angle)
                )
                if i == 0 {
                    hexPath.move(to: pt)
                } else {
                    hexPath.addLine(to: pt)
                }
            }
            hexPath.closeSubpath()

            ctx.saveGState()
            ctx.setStrokeColor(inkColor.cgColor)
            ctx.setLineWidth(1.45)
            ctx.setLineJoin(.round)
            ctx.addPath(hexPath)
            ctx.strokePath()

            // Centered geometric "H" inside the hexagon.
            let hHalfW: CGFloat = 2.45
            let hHalfH: CGFloat = 3.05
            let hPath = CGMutablePath()
            hPath.move(to: CGPoint(x: center.x - hHalfW, y: center.y - hHalfH))
            hPath.addLine(to: CGPoint(x: center.x - hHalfW, y: center.y + hHalfH))
            hPath.move(to: CGPoint(x: center.x + hHalfW, y: center.y - hHalfH))
            hPath.addLine(to: CGPoint(x: center.x + hHalfW, y: center.y + hHalfH))
            hPath.move(to: CGPoint(x: center.x - hHalfW, y: center.y))
            hPath.addLine(to: CGPoint(x: center.x + hHalfW, y: center.y))

            ctx.setLineWidth(1.5)
            ctx.setLineCap(.round)
            ctx.addPath(hPath)
            ctx.strokePath()
            ctx.restoreGState()

            if let dotColor {
                let dotCenter = CGPoint(x: 14.2, y: 3.8)
                let dotRadius: CGFloat = 2.35
                let cutoutRadius: CGFloat = 3.35

                ctx.saveGState()
                ctx.setBlendMode(.clear)
                ctx.fillEllipse(in: CGRect(
                    x: dotCenter.x - cutoutRadius,
                    y: dotCenter.y - cutoutRadius,
                    width: cutoutRadius * 2.0,
                    height: cutoutRadius * 2.0
                ))
                ctx.restoreGState()

                ctx.saveGState()
                ctx.setFillColor(dotColor.cgColor)
                ctx.fillEllipse(in: CGRect(
                    x: dotCenter.x - dotRadius,
                    y: dotCenter.y - dotRadius,
                    width: dotRadius * 2.0,
                    height: dotRadius * 2.0
                ))
                ctx.restoreGState()
            }

            return true
        }
        image.isTemplate = false
        return image
    }
}
