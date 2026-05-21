This document provides a comprehensive breakdown of the core mechanics, structural data models, and pathfinding algorithms required to programmatically solve and optimize progression in the 6-row grid-scrolling puzzle game. 

The primary objective is to maximize horizontal depth while minimizing diamond expenditure, specifically targeting a Free-to-Play (F2P) or low-cost milestone of reaching **Depth 2160** within a 7-day event period.

---

## 1. Core Game Mechanics & Rules

### 1.1 The Grid Coordinate System
The game field is an infinite horizontal conveyor belt with a fixed vertical height. For programmatic optimization, the board is viewed as a sliding window with standard dimensions:
* **Rows:** Fixed from 1 to 6 (Vertical axis).
* **Columns:** 1 to 8 visible on screen at any time (Horizontal axis).
* **Progression Direction:** Rightwards (from Column 1 toward Column 8).
* **Depth (N):** The global horizontal column index (1 <= N < infinity).
* **Map Determinism:** The map layout consists of **1000 unique stages (columns)**. After Column 1000, the sequence repeats perfectly (N mod 1000).

### 1.2 Tile Types and Shovel Costs
Advancing through a tile requires clearing it. Standard manual clearing uses Shovels:
* **Green Tile:** Costs **1 Shovel** to clear.
* **Dirt Tile:** Costs **2 Shovels** to clear.
* **Open / Cleared Spot:** Costs **0 Shovels** to cross.
* **Chest Tile:** Costs **0 Shovels** to clear/acquire.
* **Chest Tile:** Costs **0 Shovels** to clear/acquire. Can also be cleared by bombs or rockets.

### 1.3 Items on Tiles
Special items can appear on green grass tiles only. No items appear on open (clear/0) or dirt tiles:
* **Bombs:** Only on green tiles. Clears 13-tile diamond/cross pattern for 0 shovel cost.
* **Rockets:** Only on green tiles. Clears entire row for 0 shovel cost.
* **Stars (Blue/Gold):** Only on green tiles. Provide special rewards when collected.
* **No Gravity:** If a tile beneath other tiles is cleared, no falling effects occur. Physical state transitions are static.
### 1.4 Target Visibility & Scrolling
* The game displays an active viewport of **6 Rows x 8 Columns**.
* Any tile currently displayed within this 6 x 8 window can be targeted and cleared, regardless of whether a continuous clear path connects to it from the left edge.
* **Screen Scrolling Rule:** The map window shifts rightwards *only* when a horizontal line path gets fully blocked, and a new right-most tile clearing triggers the viewport to slide forward onto the next uncleared segment.

---

## 2. Inventory & Power-Up Mechanics

Power-ups clear multiple tiles simultaneously for **0 Shovel cost**. Exploiting these items is the foundation of high-depth optimization.

### 2.1 The Rocket (Horizontal Row Clear)
* **Activation Cost:** 1 Rocket.
* **Area of Effect (AoE):** Clears an entire horizontal **Row** across all 8 currently visible columns.
* **Efficiency Metric:** Instantly clears **8 tiles horizontally**, advancing horizontal visibility by shifting the window forward if the structural blockage is bypassed.

### 2.2 The Bomb (Diamond / Cross Clear)
* **Activation Cost:** 1 Bomb.
* **Area of Effect (AoE):** Clears a total of **13 tiles** configured in a diamond/cross shape centered on the targeted tile (Row, Col).
* **Volumetric Clear Grid (Relative to Center Tile):**

* Relative Column - Edge (-2): 1 tile cleared vertically (Shape: 1 center block)
* Relative Column - Inner (-1): 3 tiles cleared vertically (Shape: 3 center blocks)
* Relative Column - Center (0): 5 tiles cleared vertically (Shape: 5 center blocks)
* Relative Column - Outer (+1): 3 tiles cleared vertically (Shape: 3 center blocks)
* Relative Column - Edge (+2): 1 tile cleared vertically (Shape: 1 center block)

*Strategic Note:* Placing a bomb on Row 3 or Row 4 allows the 5-tile vertical center to clear almost an entire vertical column (5/6ths of the board height), completely neutralizing vertical walls of dirt.

### 2.3 Chest Generation & Loot Tables
* **Loot:** Every collected chest yields either **1 Rocket** or **1 Bomb**.
* **Generation State:**
    * **Loop 1 (Columns 1–1000):** Chest contents are randomized *upon collection*.
    * **Loop 2+ (Columns 1001+):** Chest locations and the specific item retrieved from them remain **static and deterministic**. The loot drops lock into a permanent seed matching the first loop's outcome.

---

## 3. Shovel & Diamond Resource Economy

To minimize real-world diamond costs, the algorithm must route purchases through a strict hierarchical efficiency tier over the 7-day event cycle.

### 3.1 Purchase Efficiency Tiers

| Tier | Source | Max Availability (7 Days) | Diamond Cost / Shovel | Total Shovels (Cumulative) | Total Diamonds (Cumulative) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | Free Daily Allowance | 14 Shovels | 0 Diamonds | 14 | 0 Diamonds |
| **2** | Daily Value Pack | 140 Shovels ($20 x 7$) | 40 Diamonds | 154 | 5,600 Diamonds |
| **3** | Direct Purchase Cap | 693 Shovels ($99 x 7$) | 120 Diamonds | 847 | 88,760 Diamonds |

---

## 4. Algorithmic Optimization Strategy

Because the map layout is repeating and finite (1000 stages), calculating the absolute path to Depth 2160 can be treated as a **Finite Horizon Shortest Path Problem** over a rolling window.

### 4.1 Graph State Vector Space
To execute a search algorithm (like Dijkstra's or A*), each point in the decision tree must be represented as a multi-dimensional state tuple:

State = ( Row, Column, Shovels, Bombs, Rockets, Diamonds_spent )

Where:
* Row: Current row anchor (1 to 6).
* Column: Absolute horizontal column depth (1 to 2160).
* Shovels: Remaining shovel inventory (0 to 847).
* Bombs, Rockets: Integer inventory values for Bombs and Rockets.
* Diamonds_spent: Cumulative diamond cost incurred (the primary metric to minimize).

### 4.2 The "Rocket Cascade" & "Bomb Loop" Heuristics
The math proves that relying solely on Tiers 1 & 2 shovel packages yields a maximum of 154 shovels, which cannot mechanically traverse 2160 columns through brute-force digging. Therefore, the pathfinder must prioritize **Resource-Positive Loops**:

1. **Rocket Cascade Search:** The algorithm scans the 8-column window for rows containing a high frequency of chests. If a Rocket is deployed on Row 3, clearing 8 tiles forward, and hits a chest that returns a Rocket, the net cost to advance 8 horizontal stages is **0 Shovels, 0 Diamonds**.
2. **Bomb Cluster Mining:** The algorithm searches for dense 13-tile clusters containing >= 2 chests. Detonating a bomb here results in an inventory profit (+1 net item gain) while vaporizing obstructing dirt blocks.



(human)Additional Rewards:


Stars only appear on green tiles
Blue Stars
Gold Start

