const WIDTH = 1600;
const HEIGHT = 1000;
const NODE_COUNT = 70;
const LINK_DISTANCE = 190;

function seeded(seed: number) {
  let state = seed;
  return () => {
    state = (state * 1664525 + 1013904223) % 4294967296;
    return state / 4294967296;
  };
}

// Server and browser trig functions can differ in the last bits; rounding keeps hydration stable.
const round = (value: number, digits = 1) => Number(value.toFixed(digits));

function buildNetwork() {
  const random = seeded(20260529);
  const nodes = Array.from({ length: NODE_COUNT }, (_, index) => {
    // Bias nodes toward a loose ring so the figure reads as a globe, like the reference.
    const angle = random() * Math.PI * 2;
    const radius = 220 + random() * 260 + (index % 5 === 0 ? random() * 260 : 0);
    return {
      x: round(WIDTH * 0.62 + Math.cos(angle) * radius * 1.15),
      y: round(HEIGHT * 0.42 + Math.sin(angle) * radius * 0.85),
      r: round(1 + random() * 1.8),
      lit: random() > 0.9,
    };
  });
  const links: Array<[number, number, number]> = [];
  for (let a = 0; a < nodes.length; a += 1) {
    for (let b = a + 1; b < nodes.length; b += 1) {
      const distance = Math.hypot(nodes[a].x - nodes[b].x, nodes[a].y - nodes[b].y);
      if (distance < LINK_DISTANCE) {
        links.push([a, b, round((1 - distance / LINK_DISTANCE) * 0.55, 3)]);
      }
    }
  }
  return { nodes, links };
}

const network = buildNetwork();

export function NetworkBackdrop() {
  return (
    <svg
      className="network-backdrop"
      viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
      preserveAspectRatio="xMidYMid slice"
      aria-hidden
      focusable="false"
    >
      <defs>
        <radialGradient id="backdrop-glow" cx="62%" cy="42%" r="45%">
          <stop offset="0%" stopColor="#61892F" stopOpacity="0.16" />
          <stop offset="100%" stopColor="#222629" stopOpacity="0" />
        </radialGradient>
      </defs>
      <rect width={WIDTH} height={HEIGHT} fill="url(#backdrop-glow)" />
      <g stroke="#6B6E70" strokeWidth="0.7">
        {network.links.map(([a, b, strength]) => (
          <line
            key={`${a}-${b}`}
            x1={network.nodes[a].x}
            y1={network.nodes[a].y}
            x2={network.nodes[b].x}
            y2={network.nodes[b].y}
            strokeOpacity={strength}
          />
        ))}
      </g>
      {network.nodes.map((node, index) => (
        <circle
          key={index}
          cx={node.x}
          cy={node.y}
          r={node.lit ? node.r + 1 : node.r}
          fill={node.lit ? "#86C232" : "#6B6E70"}
          fillOpacity={node.lit ? 0.9 : 0.6}
        />
      ))}
    </svg>
  );
}
