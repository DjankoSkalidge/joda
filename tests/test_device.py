"""What the device servers share (jdas.device, ADR 0036, ADR 0047): the address they listen on, and the link."""

import io

import pytest

from jdas.device.serve import LINK_PREFIX, AddressRefused, choose_host, print_link


@pytest.mark.parametrize("host", ["192.168.1.20", "10.0.0.5", "172.16.3.4", "127.0.0.1", "100.101.102.103"])
def test_a_home_network_address_is_taken(host):
    assert choose_host(host) == host


@pytest.mark.parametrize("host", ["0.0.0.0", "8.8.8.8", "::1", "my-desktop.local", "999.1.1.1"])
def test_other_addresses_are_refused(host):
    with pytest.raises(AddressRefused):
        choose_host(host)


def test_without_host_the_address_of_the_network_is_found():
    assert choose_host(None, find=lambda: "192.168.1.7") == "192.168.1.7"
    with pytest.raises(AddressRefused, match="no network"):
        choose_host(None, find=lambda: None)


def test_the_link_is_printed_with_a_qr_code():
    out = io.StringIO()

    print_link("http://192.168.1.20:8360/signin?token=x", out)

    lines = out.getvalue().splitlines()
    assert lines[0] == f"{LINK_PREFIX}http://192.168.1.20:8360/signin?token=x"
    assert any("█" in line for line in lines)  # the code, drawn with blocks
