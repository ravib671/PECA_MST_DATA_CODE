import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch, Polygon
import numpy as np
from matplotlib import transforms

def draw_vehicle(ax, x, y, scale=4, angle_deg=0):
    """
    Draw a top-view vehicle rotated to match road direction.
    """

    # Rotate all vehicle components around its center
    trans = (
        transforms.Affine2D()
        .rotate_deg_around(x, y, angle_deg)
        + ax.transData
    )

    # Vehicle body
    body = Rectangle(
        (x - 1.6 * scale, y - 0.8 * scale),
        3.2 * scale,
        1.6 * scale,
        linewidth=1.2,
        edgecolor="black",
        facecolor="#4C78A8",
        transform=trans,
        zorder=9
    )
    ax.add_patch(body)

    # Windshield / roof
    roof = Rectangle(
        (x - 0.9 * scale, y - 0.5 * scale),
        1.8 * scale,
        1.0 * scale,
        linewidth=1.0,
        edgecolor="black",
        facecolor="#A0CBE8",
        transform=trans,
        zorder=10
    )
    ax.add_patch(roof)

    # Wheels
    wheel_specs = [
        (x - 1.9 * scale, y - 0.95 * scale),
        (x + 1.5 * scale, y - 0.95 * scale),
        (x - 1.9 * scale, y + 0.55 * scale),
        (x + 1.5 * scale, y + 0.55 * scale),
    ]

    for wx, wy in wheel_specs:
        wheel = Rectangle(
            (wx, wy),
            0.4 * scale,
            0.4 * scale,
            linewidth=1.0,
            edgecolor="black",
            facecolor="black",
            transform=trans,
            zorder=10
        )
        ax.add_patch(wheel)



def draw_base_station(ax, x, y, scale=4):
    """
    Draw a simple base-station/tower symbol.
    """
    # Tower triangle
    tower = Polygon(
        [
            (x, y + 2.2 * scale),
            (x - 1.2 * scale, y - 1.6 * scale),
            (x + 1.2 * scale, y - 1.6 * scale),
        ],
        closed=True,
        edgecolor="black",
        facecolor="#B07AA1",
        linewidth=1.2,
        zorder=6
    )
    ax.add_patch(tower)

    # Cross bars
    ax.plot([x - 0.8 * scale, x + 0.8 * scale], [y + 0.5 * scale, y + 0.5 * scale],
            color="black", linewidth=1.0, zorder=7)
    ax.plot([x - 0.5 * scale, x + 0.5 * scale], [y - 0.4 * scale, y - 0.4 * scale],
            color="black", linewidth=1.0, zorder=7)

    # Radio waves
    for r in [2.4, 3.2]:
        theta = np.linspace(-0.8, 0.8, 80)
        ax.plot(
            x - r * scale * np.cos(theta),
            y + 2.2 * scale + r * scale * np.sin(theta),
            color="#7F7F7F",
            linewidth=1.0,
            zorder=5
        )
        ax.plot(
            x + r * scale * np.cos(theta),
            y + 2.2 * scale + r * scale * np.sin(theta),
            color="#7F7F7F",
            linewidth=1.0,
            zorder=5
        )


def draw_sensor(ax, x, y, r=1.2):
    """
    Draw a sensor node.
    """
    outer = Circle((x, y), radius=r, edgecolor="black",
                   facecolor="#59A14F", linewidth=0.9, zorder=5)
    inner = Circle((x, y), radius=0.45 * r, edgecolor="black",
                   facecolor="white", linewidth=0.7, zorder=6)
    ax.add_patch(outer)
    ax.add_patch(inner)


def draw_road(ax, points, width=6, edge="#666666", fill="#D9D9D9", z=2):
    """
    Draw a road as thick polyline.
    """
    x, y = zip(*points)
    ax.plot(x, y, color=edge, linewidth=width + 2, solid_capstyle="round", zorder=z)
    ax.plot(x, y, color=fill, linewidth=width, solid_capstyle="round", zorder=z + 0.1)


def draw_arrow_on_segment(ax, p1, p2, color="#D62728", lw=1.8, scale=16):
    """
    Draw directional arrow from p1 to p2.
    """
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle='-|>',
        mutation_scale=scale,
        linewidth=lw,
        color=color,
        zorder=8
    )
    ax.add_patch(arr)


def main():
    fig, ax = plt.subplots(figsize=(10, 7))

    # Limits / canvas
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 80)
    ax.set_aspect('equal')

    # Background region (forest)
    background = Rectangle((0, 0), 100, 80,
                           facecolor="#EAF5E6", edgecolor="black",
                           linewidth=1.2, zorder=0)
    ax.add_patch(background)

    # A few faint tree-like dots for texture
    np.random.seed(7)
    tree_x = np.random.uniform(3, 97, 120)
    tree_y = np.random.uniform(3, 77, 120)
    ax.scatter(tree_x, tree_y, s=8, color="#B7D7A8", alpha=0.45, zorder=0.5)

    # Road network
    road1 = [(8, 70), (20, 62), (35, 56), (48, 48), (62, 42), (78, 38), (92, 34)]
    road2 = [(12, 18), (24, 26), (38, 34), (52, 44), (66, 58), (80, 67)]
    road3 = [(20, 62), (22, 48), (24, 36), (24, 26)]
    road4 = [(48, 48), (44, 60), (40, 70)]
    road5 = [(62, 42), (60, 28), (58, 14)]
    road6 = [(38, 34), (50, 30), (65, 28), (82, 24)]

    for road in [road1, road2, road3, road4, road5, road6]:
        draw_road(ax, road, width=6)

    # Sensor nodes (manually chosen for balanced appearance)
    sensors = [
        (10, 58), (14, 48), (16, 38), (18, 28),
        (28, 66), (30, 50), (32, 42), (34, 22),
        (42, 62), (44, 52), (46, 40), (48, 20),
        (56, 64), (58, 50), (60, 36), (62, 18),
        (70, 60), (72, 48), (74, 30), (78, 52),
        (82, 42), (86, 26), (88, 58)
    ]

    for sx, sy in sensors:
        draw_sensor(ax, sx, sy, r=1.1)

    # Mobile sink (vehicle) placed on road2
     

    vehicle_x, vehicle_y = 52, 44

    # Road2 segment: (52, 44) -> (66, 58)
    p1 = (52, 44)
    p2 = (66, 58)

    vehicle_angle = np.degrees(
        np.arctan2(
            p2[1] - p1[1],
            p2[0] - p1[0]
        )
    )

    draw_vehicle(
        ax,
        vehicle_x,
        vehicle_y,
        scale=1.8,
        angle_deg=vehicle_angle
    )
       

    # Direction arrows along path
    # draw_arrow_on_segment(ax, (38, 34), (46, 40), color="#D62728")
    # # draw_arrow_on_segment(ax, (46, 40), (56, 47), color="#D62728")
    # draw_arrow_on_segment(ax, (56, 47), (66, 58), color="#D62728")

        # First arrow: tail a little after first sensor, head just before middle sensor
    draw_arrow_on_segment(ax, (39.5, 35.2), (44.8, 39.0), color="#D62728")

        # draw_arrow_on_segment(ax, (46, 40), (56, 47), color="#D62728")   # removed

    draw_arrow_on_segment(ax, (60, 52), (66, 58), color="#D62728")

    # Base station
    draw_base_station(ax, 90, 68, scale=1.8)

    # Dashed communication indication between road / sink and BS
    ax.plot([66, 90], [58, 68], linestyle="--", color="#7F7F7F",
            linewidth=1.4, zorder=4)

    # Labels
    ax.text(44, 44.8, "Mobile sink", fontsize=11, ha="center", va="bottom")
    ax.text(90, 73.0, "Base station", fontsize=11, ha="center", va="bottom")
    ax.text(12, 74.0, "Road network", fontsize=11, ha="left")
    ax.text(6, 6, "Sensor field", fontsize=11, ha="left")

    # Tiny legend drawn manually to keep figure clean
    # sensor
    draw_sensor(ax, 8, 78.5, r=0.9)
    ax.text(10.2, 78.5, "Sensor node", va="center", fontsize=10)

    # road sample
    ax.plot([32, 38], [78.5, 78.5], color="#666666", linewidth=8, solid_capstyle="round", zorder=10)
    ax.plot([32, 38], [78.5, 78.5], color="#D9D9D9", linewidth=6, solid_capstyle="round", zorder=11)
    ax.text(40, 78.5, "Road", va="center", fontsize=10)

    # movement sample
    sample_arrow = FancyArrowPatch((56, 78.5), (63, 78.5), arrowstyle='-|>',
                                   mutation_scale=15, linewidth=1.8,
                                   color="#D62728", zorder=10)
    ax.add_patch(sample_arrow)
    ax.text(65, 78.5, "Sink movement", va="center", fontsize=10)

    # Clean appearance
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)

    plt.tight_layout()
    plt.savefig("Fig1.svg", bbox_inches="tight", pad_inches=0,)
    plt.savefig("Fig1.png", dpi=600, bbox_inches="tight", pad_inches=0,)
    plt.savefig("Fig1.eps", format="eps", bbox_inches="tight", pad_inches=0,)
    plt.show()


if __name__ == "__main__":
    main()