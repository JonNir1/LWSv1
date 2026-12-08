"""Create amplitude_sensitivity.png: remove whole target-overlapping DIS visits.

All other settings, LWS/TR inputs, and DIS filtering thresholds are unchanged.
"""
from plot_amplitude import main, parse_paths

if __name__ == '__main__':
    main(sensitivity=True, **vars(parse_paths()))
