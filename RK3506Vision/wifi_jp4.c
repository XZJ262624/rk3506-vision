/* Called with JP4 GPIO handles held. GPIO v2 write masks isolate these pins. */
#include <stdint.h>

void jp4_exchange(volatile uint32_t *bank, const uint8_t *tx, uint8_t *rx, unsigned count)
{
    const uint32_t clk = 1u << 1, mosi = 1u << 3, miso = 1u << 6, cs = 1u << 7;
    bank[0] = cs << 16;
    for (unsigned i = 0; i < count; ++i) {
        unsigned response = 0;
        for (unsigned mask = 128; mask; mask >>= 1) {
            uint32_t data = (tx[i] & mask) ? mosi : 0;
            bank[0] = ((clk | mosi) << 16) | data;
            (void)bank[0x70 / 4];
            bank[0] = (clk << 16) | clk;
            if (bank[0x70 / 4] & miso)
                response |= mask;
        }
        rx[i] = response;
    }
    bank[0] = clk << 16;
    bank[0] = (cs << 16) | cs;
}
