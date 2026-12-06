// Original SVG illustration of terraced hill farms, drawn in the TerraWise palette.
// It is a local asset (no external image host), so it always loads during a demo.

// The terraced hill is one curve; each terrace edge is the same curve moved down.
function terraceCurve(offset) {
  const y = (value) => value + offset
  return `M0 ${y(300)} C120 ${y(230)} 220 ${y(200)} 330 ${y(215)} C430 ${y(228)} 520 ${y(270)} 600 ${y(300)}`
}

export default function TerraceIllustration({ className }) {
  const terraceOffsets = [14, 30, 48, 68, 90, 114, 140]
  return (
    <svg
      className={className}
      viewBox="0 0 600 460"
      role="img"
      aria-label="Illustration of terraced farm fields on hills under a rising sun"
      preserveAspectRatio="xMidYMid slice"
    >
      <defs>
        <linearGradient id="tw-sky" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#FBF8F1" />
          <stop offset="1" stopColor="#EFE3CF" />
        </linearGradient>
        <clipPath id="tw-hill">
          <path d={`${terraceCurve(0)} L600 460 L0 460 Z`} />
        </clipPath>
      </defs>

      <rect width="600" height="460" fill="url(#tw-sky)" />

      {/* Sun */}
      <circle cx="430" cy="120" r="46" fill="none" stroke="#B89555" strokeWidth="1.5" />
      <circle cx="430" cy="120" r="34" fill="#E8D3A8" opacity="0.7" />

      {/* Distant ranges */}
      <path d="M0 230 L90 150 L150 195 L240 110 L330 190 L400 150 L480 205 L560 140 L600 175 L600 460 L0 460 Z"
        fill="#795C73" opacity="0.22" />
      <path d="M0 265 L70 215 L160 250 L250 190 L350 245 L450 205 L540 250 L600 225 L600 460 L0 460 Z"
        fill="#795C73" opacity="0.38" />

      {/* Main terraced hill (deep plum) with antique-gold terrace edges */}
      <path d={`${terraceCurve(0)} L600 460 L0 460 Z`} fill="#45243F" />
      <g clipPath="url(#tw-hill)" fill="none" stroke="#B89555" strokeWidth="1.1" opacity="0.85">
        {terraceOffsets.map((offset) => (
          <path key={offset} d={terraceCurve(offset)} />
        ))}
      </g>

      {/* Foreground hill (maroon) with sand-coloured furrows */}
      <path d="M0 460 L0 385 C150 338 262 348 380 378 C470 400 540 392 600 372 L600 460 Z" fill="#702C43" />
      <g fill="none" stroke="#E8DDCB" strokeWidth="1" opacity="0.55">
        <path d="M0 405 C150 360 262 370 380 400 C470 420 540 412 600 394" />
        <path d="M0 428 C150 385 262 393 380 422 C470 442 540 434 600 416" />
        <path d="M0 450 C150 410 262 416 380 444 C470 462 540 456 600 438" />
      </g>
    </svg>
  )
}
