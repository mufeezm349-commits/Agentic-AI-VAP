# TVS Clamp, MOSFET Thermal Derating & Motor Fault Rules
- IRF540N reference parameters: Rds(on) = 0.044 ohm at 25 C (derates up to 0.077 ohm at high temperature), R_theta_JA = 62.0 C/W without heatsink or 12.5 C/W with extruded heatsink.
- Ohmic conduction power loss formula: P_loss = I_d^2 * Rds(on); estimated junction temperature T_j = T_a + (P_loss * R_theta_JA), absolute maximum T_j = 175 C.
- Inductive ringing fault: Vds peak exceeding 100 V risks MOSFET avalanche breakdown; inspect TVS diode clamp, RC snubber, and gate resistor.
- Thermal runaway fault: enclosure or heatsink temperature exceeding 85 C triggers CRITICAL thermal derating; inspect cooling fan, thermal paste, and phase current load.
- Transient brownout fault: 24 V supply bus dropping below 18.0 V causes gate-drive undervoltage lockout (UVLO) and increased Rds(on) heating; inspect PSU rail and bulk decoupling capacitors.
