from __future__ import annotations

from nba_sim.config import GameLine

SLATE_2026_11_04: tuple[GameLine, ...] = (
    GameLine("ATL", "WAS", 1.5, None, "pickswise ML ATL -130 / WAS +105 -> ATL ~ -1.5"),
    GameLine("CHA", "BKN", 2.5, 214.5, "iHeart: CHA -2.5, total 214.5"),
    GameLine("UTA", "NOP", -5.5, None, "pickswise ML NOP -245 / UTA +195 -> NOP ~ -5.5"),
    GameLine("MIL", "BOS", -2.5, None, "no line found; home-court default BOS -2.5"),
    GameLine("PHI", "DET", -1.5, 218.5, "Fox/iHeart: DET -1.5, total 218.5"),
    GameLine("IND", "MEM", -4.0, None, "OG.com market 68% / 39% -> MEM ~ -4"),
    GameLine("CLE", "OKC", -2.5, 228.5, "FanDuel Research: OKC -2.5, total 228.5"),
    GameLine("MIN", "HOU", -9.5, 224.5, "FanDuel Research: HOU -9.5, total 224.5"),
    GameLine("POR", "PHX", 2.5, None, "OG.com market POR 65% / PHX 47% -> POR ~ -2.5"),
    GameLine("CHI", "NYK", -10.5, None, "Kalshi/Polymarket ML NYK -441 / CHI +426 -> NYK ~ -10.5"),
    GameLine("TOR", "DEN", -4.5, None, "pickswise ML DEN -200 / TOR +165 -> DEN ~ -4.5"),
)
