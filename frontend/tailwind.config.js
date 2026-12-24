/** @type {import('tailwindcss').Config} */
module.exports = {
  content: [
    "./src/**/*.{js,jsx,ts,tsx}",
  ],
  theme: {
    extend: {
      // Colours and lettering of Warsaw street signs: white on navy, with a red strip for the district
      colors: {
        plate: '#0b2f5b',
        'plate-soft': '#e6edf6',
        paper: '#f3f5f8',
        ink: '#142033',
        quiet: '#5b6675',
        line: '#d8dee7',
        lost: '#d4213d',      // people who found no bike, everywhere in the simulator
        truck: '#f47230',
      },
      fontFamily: {
        sign: ['Overpass', 'system-ui', 'sans-serif'],
      },
    },
  },
  plugins: [],
}
