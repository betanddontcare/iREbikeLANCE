import React, { useState } from 'react';

// Number field that keeps the typed text while it is being edited, so that "-", "0." or an empty field
// are possible on the way to a number. Only complete numbers reach the application state.
const NumberInput = ({ value, onChange, integer = false, ...inputProps }) => {
  const [draft, setDraft] = useState(null); // null when the field is not being edited

  const handleChange = (e) => {
    setDraft(e.target.value);
    const number = integer ? parseInt(e.target.value, 10) : parseFloat(e.target.value);
    if (Number.isFinite(number)) onChange(number);
  };

  return (
    <input
      type="number"
      {...inputProps}
      value={draft ?? value}
      onChange={handleChange}
      onBlur={() => setDraft(null)}
    />
  );
};

export default NumberInput;
