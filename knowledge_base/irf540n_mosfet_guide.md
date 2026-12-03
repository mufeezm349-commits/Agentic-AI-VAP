# IRF540N Power MOSFET & Industrial Motor Driver Reference

- **Maximum Drain-Source Voltage (Vds)**: 100 V. Inductive switching spikes (ringing) above 100 V can trigger avalanche breakdown; use a TVS clamp diode or RC snubber.
- **On-State Resistance (Rds(on))**: 0.044 ohm at 25 C. Ohmic conduction power loss is P_loss = I_d^2 * Rds(on).
- **Thermal Limits**: Maximum junction temperature T_j = 175 C. Junction-to-ambient thermal resistance R_theta_JA is 62.0 C/W without a heatsink or 12.5 C/W with an extruded heatsink.
- **Enclosure & Supply Limits**: Keep sealed IP65 enclosure temperature below 85 C and 24 V supply bus above 18.0 V to prevent undervoltage lockout (UVLO) brownouts.
