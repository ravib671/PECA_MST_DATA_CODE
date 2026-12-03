
from __future__ import annotations

import math
import numpy as np

DEFAULT_INITIAL_ENERGY_J = 0.5
DEFAULT_PACKET_BITS = 4000
DEFAULT_E_ELEC = 50e-9
DEFAULT_E_FS = 10e-12
DEFAULT_E_MP = 0.0013e-12
DEFAULT_CONTACT_DISTANCE_M = 1.0
EPS = 1e-15


def _edge_weight(graph, u, v):
    nbrs = graph[u]
    if isinstance(nbrs, dict):
        return float(nbrs[v])

    for item in nbrs:
        if isinstance(item, (tuple, list)) and len(item) >= 2 and item[0] == v:
            return float(item[1])

    raise KeyError(f"Edge ({u}, {v}) not found.")


def _all_nodes(graph):
    if isinstance(graph, dict):
        nodes = set(graph.keys())
        iterable = graph.items()
    else:
        nodes = set(range(len(graph)))
        iterable = enumerate(graph)

    for _, nbrs in iterable:
        if isinstance(nbrs, dict):
            nodes.update(nbrs.keys())
        else:
            for item in nbrs:
                if isinstance(item, (tuple, list)) and item:
                    nodes.add(item[0])

    return sorted(nodes)


def threshold_distance(e_fs=DEFAULT_E_FS, e_mp=DEFAULT_E_MP):
    return math.sqrt(e_fs / e_mp)


def tx_energy(
    packet_bits,
    distance_m,
    e_elec=DEFAULT_E_ELEC,
    e_fs=DEFAULT_E_FS,
    e_mp=DEFAULT_E_MP,
):
    d0 = threshold_distance(e_fs, e_mp)

    if distance_m < d0:
        return packet_bits * (e_elec + e_fs * distance_m**2)

    return packet_bits * (e_elec + e_mp * distance_m**4)


def rx_energy(packet_bits, e_elec=DEFAULT_E_ELEC):
    return packet_bits * e_elec


def compute_round_energy(
    graph,
    routing_result,
    gateways,
    sink=0,
    initial_energy_j=DEFAULT_INITIAL_ENERGY_J,
    packet_bits=DEFAULT_PACKET_BITS,
    e_elec=DEFAULT_E_ELEC,
    e_fs=DEFAULT_E_FS,
    e_mp=DEFAULT_E_MP,
    contact_distance_m=DEFAULT_CONTACT_DISTANCE_M,
):
    """
    One data-collection round:
    - every non-sink sensor generates one packet;
    - packets follow routing_result routes to gateways;
    - gateways forward all assigned packets to the visiting mobile sink;
    - mobile-sink energy is excluded;
    - no packet aggregation is assumed.
    """

    nodes = [n for n in _all_nodes(graph) if n != sink]
    gateway_set = set(gateways)

    assignment = routing_result["assignment"]
    routes = routing_result["routes"]

    if set(assignment) != set(nodes):
        raise RuntimeError(
            "Routing assignment must contain exactly all non-sink sensors."
        )

    tx_j = {n: 0.0 for n in nodes}
    rx_j = {n: 0.0 for n in nodes}

    sensor_tx_packets = {n: 0 for n in nodes}
    sensor_rx_packets = {n: 0 for n in nodes}
    relay_forward_packets = {n: 0 for n in nodes}
    sink_contact_tx_packets = {n: 0 for n in nodes}

    gateway_packet_load = {g: 0 for g in gateways}

    # Sensor-to-gateway forwarding.
    for source, gateway in assignment.items():

        gateway_packet_load[gateway] += 1
        path = routes[source]

        if path[0] != source or path[-1] != gateway:
            raise RuntimeError(
                f"Invalid route for source {source}: {path}"
            )

        # The mobile sink must never be used as an intermediate
        # sensor-to-gateway relay.
        if sink in path:
            raise RuntimeError(
                f"Invalid sensor-to-gateway route for source {source}: "
                f"path contains sink node {sink}: {path}"
            )

        for i in range(len(path) - 1):
            u = path[i]
            v = path[i + 1]
            d = _edge_weight(graph, u, v)

            tx_j[u] += tx_energy(
                packet_bits,
                d,
                e_elec,
                e_fs,
                e_mp,
            )

            rx_j[v] += rx_energy(
                packet_bits,
                e_elec,
            )

            sensor_tx_packets[u] += 1
            sensor_rx_packets[v] += 1

            if u != source and u not in gateway_set:
                relay_forward_packets[u] += 1

    # Gateway-to-mobile-sink transfer at close range.
    gateway_tx_per_packet = tx_energy(
        packet_bits,
        contact_distance_m,
        e_elec,
        e_fs,
        e_mp,
    )

    for gateway, count in gateway_packet_load.items():
        tx_j[gateway] += count * gateway_tx_per_packet
        sink_contact_tx_packets[gateway] += count

    total_j = {
        n: tx_j[n] + rx_j[n]
        for n in nodes
    }

    values = np.array(
        [total_j[n] for n in nodes],
        dtype=float,
    )

    max_energy_node = max(
        nodes,
        key=lambda n: total_j[n],
    )

    max_energy = total_j[max_energy_node]

    if max_energy <= EPS:
        fnd_cont = math.inf
        fnd_completed = math.inf
    else:
        fnd_cont = initial_energy_j / max_energy
        fnd_completed = int(math.floor(fnd_cont))

    gateway_values = np.array(
        [total_j[g] for g in gateways],
        dtype=float,
    )

    non_gateway_nodes = [
        n for n in nodes
        if n not in gateway_set
    ]

    relay_nodes = [
        n for n in non_gateway_nodes
        if sensor_rx_packets[n] > 0
    ]

    relay_values = np.array(
        [total_j[n] for n in relay_nodes],
        dtype=float,
    ) if relay_nodes else np.array([], dtype=float)

    per_node = {}

    for n in nodes:
        if n in gateway_set:
            role = "gateway"
        elif sensor_rx_packets[n] > 0:
            role = "relay"
        else:
            role = "sensor"

        per_node[n] = {
            "role": role,
            "tx_energy_j": tx_j[n],
            "rx_energy_j": rx_j[n],
            "total_energy_j": total_j[n],
            "sensor_tx_packets": sensor_tx_packets[n],
            "sensor_rx_packets": sensor_rx_packets[n],
            "relay_forward_packets": relay_forward_packets[n],
            "sink_contact_tx_packets": sink_contact_tx_packets[n],
            "gateway_packet_load": (
                gateway_packet_load[n]
                if n in gateway_set
                else 0
            ),
        }

    return {
        "initial_energy_j": initial_energy_j,
        "packet_bits": packet_bits,
        "threshold_distance_m": threshold_distance(e_fs, e_mp),
        "contact_distance_m": contact_distance_m,
        "sensor_count": len(nodes),
        "gateway_count": len(gateways),
        "gateway_packet_loads": gateway_packet_load,

        "total_energy_per_round_j": float(np.sum(values)),
        "avg_node_energy_per_round_j": float(np.mean(values)),
        "node_energy_sd_j": float(np.std(values, ddof=0)),

        "max_node_energy_per_round_j": float(max_energy),
        "max_energy_node": max_energy_node,
        "max_energy_node_role": per_node[max_energy_node]["role"],

        "avg_gateway_energy_per_round_j": float(np.mean(gateway_values)),
        "max_gateway_energy_per_round_j": float(np.max(gateway_values)),

        "avg_relay_energy_per_round_j": (
            float(np.mean(relay_values))
            if len(relay_values)
            else 0.0
        ),

        "relay_node_count": len(relay_nodes),

        "fnd_rounds_continuous": float(fnd_cont),
        "fnd_completed_rounds": fnd_completed,

        "per_node": per_node,
    }
