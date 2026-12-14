module top_daq (
    input  wire        clk,             // 50 MHz

    // AD7606 16-bit parallel interface
    output wire        ad7606_reset,
    output wire        ad7606_convstAB,
    output wire        ad7606_cs,
    output wire        ad7606_rd,
    input  wire        ad7606_busy,
    input  wire        ad7606_frstdata,
    input  wire [15:0] ad7606_data,

    // Eight TMUX6208 devices share these four control lines
    output wire        mux_a0,
    output wire        mux_a1,
    output wire        mux_a2,
    output wire        mux_en,

    // UART and status LEDs
    output wire        uart_txd,
    output wire        led_red,
    output wire        led_blue
);

    // ----------------------------------------------------------------
    // Acquisition configuration
    // ----------------------------------------------------------------
    localparam integer CLK_HZ             = 50000000;
    localparam integer TARGET_FPS         = 40;
    localparam integer MUX_COUNT          = 8;
    localparam integer MUX_SETTLE_CYCLES  = 100000; // 2.000 ms
    localparam integer SLOT_CYCLES        = CLK_HZ / (TARGET_FPS * MUX_COUNT);
    localparam integer ADC_RESET_CYCLES   = 50000;  // 1.000 ms
    localparam integer ADC_TIMEOUT_CYCLES = 50000;  // 1.000 ms
    localparam integer CONV_LOW_CYCLES    = 5;      // 100 ns
    localparam integer CS_SETUP_CYCLES    = 2;      // 40 ns
    localparam integer RD_LOW_CYCLES      = 8;      // 160 ns
    localparam integer RD_HIGH_CYCLES     = 4;      // 80 ns
    localparam integer BAUD_DIV           = 50;     // 1 Mbps at 50 MHz

    // UART packet:
    // A5 5A + frame_id(u16 LE) + Pad1..Pad64(int16 LE) + 00 00 80 7F
    // Total length = 136 bytes.

    // ----------------------------------------------------------------
    // AD7606 power-on reset
    // ----------------------------------------------------------------
    reg [15:0] por_cnt = 16'd0;
    reg        por_rst_high = 1'b1;

    always @(posedge clk) begin
        if (por_cnt < ADC_RESET_CYCLES - 1) begin
            por_cnt <= por_cnt + 1'b1;
            por_rst_high <= 1'b1;
        end else begin
            por_rst_high <= 1'b0;
        end
    end

    assign ad7606_reset = por_rst_high;

    // BUSY and FRSTDATA originate in the ADC clock domain. Synchronize
    // them before the FPGA state machines use them.
    reg busy_meta = 1'b0;
    reg busy_sync = 1'b0;
    reg frstdata_meta = 1'b0;
    reg frstdata_sync = 1'b0;

    always @(posedge clk) begin
        busy_meta <= ad7606_busy;
        busy_sync <= busy_meta;
        frstdata_meta <= ad7606_frstdata;
        frstdata_sync <= frstdata_meta;
    end

    // ----------------------------------------------------------------
    // AD7606 conversion and 8-channel parallel read state machine
    // ----------------------------------------------------------------
    localparam [3:0] ADC_IDLE           = 4'd0;
    localparam [3:0] ADC_CONV_LOW       = 4'd1;
    localparam [3:0] ADC_WAIT_BUSY_HIGH = 4'd2;
    localparam [3:0] ADC_WAIT_BUSY_LOW  = 4'd3;
    localparam [3:0] ADC_CS_SETUP       = 4'd4;
    localparam [3:0] ADC_RD_LOW         = 4'd5;
    localparam [3:0] ADC_RD_HIGH        = 4'd6;

    reg [3:0]  adc_state = ADC_IDLE;
    reg [31:0] adc_timer = 32'd0;
    reg [2:0]  adc_channel = 3'd0;
    reg        convst_r = 1'b1;
    reg        cs_r = 1'b1;
    reg        rd_r = 1'b1;
    reg [15:0] adc_data_reg [0:7];
    reg        adc_start = 1'b0;
    reg        adc_data_ready = 1'b0;
    reg        adc_timeout_pulse = 1'b0;
    reg        adc_timeout_latched = 1'b0;
    reg        frstdata_error_latched = 1'b0;

    assign ad7606_convstAB = convst_r;
    assign ad7606_cs       = cs_r;
    assign ad7606_rd       = rd_r;

    always @(posedge clk) begin
        adc_data_ready <= 1'b0;
        adc_timeout_pulse <= 1'b0;

        if (por_rst_high) begin
            adc_state <= ADC_IDLE;
            adc_timer <= 32'd0;
            adc_channel <= 3'd0;
            convst_r <= 1'b1;
            cs_r <= 1'b1;
            rd_r <= 1'b1;
            adc_timeout_latched <= 1'b0;
            frstdata_error_latched <= 1'b0;
        end else begin
            case (adc_state)
                ADC_IDLE: begin
                    convst_r <= 1'b1;
                    cs_r <= 1'b1;
                    rd_r <= 1'b1;
                    adc_timer <= 32'd0;

                    if (adc_start) begin
                        convst_r <= 1'b0;
                        adc_state <= ADC_CONV_LOW;
                    end
                end

                ADC_CONV_LOW: begin
                    if (adc_timer < CONV_LOW_CYCLES - 1) begin
                        adc_timer <= adc_timer + 1'b1;
                    end else begin
                        convst_r <= 1'b1;
                        adc_timer <= 32'd0;
                        adc_state <= ADC_WAIT_BUSY_HIGH;
                    end
                end

                ADC_WAIT_BUSY_HIGH: begin
                    if (busy_sync) begin
                        adc_timer <= 32'd0;
                        adc_state <= ADC_WAIT_BUSY_LOW;
                    end else if (adc_timer < ADC_TIMEOUT_CYCLES - 1) begin
                        adc_timer <= adc_timer + 1'b1;
                    end else begin
                        adc_timeout_pulse <= 1'b1;
                        adc_timeout_latched <= 1'b1;
                        adc_state <= ADC_IDLE;
                    end
                end

                ADC_WAIT_BUSY_LOW: begin
                    if (!busy_sync) begin
                        cs_r <= 1'b0;
                        rd_r <= 1'b1;
                        adc_channel <= 3'd0;
                        adc_timer <= 32'd0;
                        adc_state <= ADC_CS_SETUP;
                    end else if (adc_timer < ADC_TIMEOUT_CYCLES - 1) begin
                        adc_timer <= adc_timer + 1'b1;
                    end else begin
                        adc_timeout_pulse <= 1'b1;
                        adc_timeout_latched <= 1'b1;
                        adc_state <= ADC_IDLE;
                    end
                end

                ADC_CS_SETUP: begin
                    if (adc_timer < CS_SETUP_CYCLES - 1) begin
                        adc_timer <= adc_timer + 1'b1;
                    end else begin
                        rd_r <= 1'b0;
                        adc_timer <= 32'd0;
                        adc_state <= ADC_RD_LOW;
                    end
                end

                ADC_RD_LOW: begin
                    if (adc_timer < RD_LOW_CYCLES - 1) begin
                        adc_timer <= adc_timer + 1'b1;
                    end else begin
                        adc_data_reg[adc_channel] <= ad7606_data;

                        // FRSTDATA is diagnostic only; acquisition continues if
                        // it is missing, but the red LED latches on.
                        if ((adc_channel == 3'd0) && !frstdata_sync)
                            frstdata_error_latched <= 1'b1;

                        rd_r <= 1'b1;
                        adc_timer <= 32'd0;
                        adc_state <= ADC_RD_HIGH;
                    end
                end

                ADC_RD_HIGH: begin
                    if (adc_timer < RD_HIGH_CYCLES - 1) begin
                        adc_timer <= adc_timer + 1'b1;
                    end else if (adc_channel == 3'd7) begin
                        cs_r <= 1'b1;
                        adc_data_ready <= 1'b1;
                        adc_timer <= 32'd0;
                        adc_state <= ADC_IDLE;
                    end else begin
                        adc_channel <= adc_channel + 1'b1;
                        rd_r <= 1'b0;
                        adc_timer <= 32'd0;
                        adc_state <= ADC_RD_LOW;
                    end
                end

                default: begin
                    convst_r <= 1'b1;
                    cs_r <= 1'b1;
                    rd_r <= 1'b1;
                    adc_state <= ADC_IDLE;
                end
            endcase
        end
    end

    // ----------------------------------------------------------------
    // TMUX6208 address scan and Pad1..Pad64 frame assembly
    // ----------------------------------------------------------------
    reg [2:0] mux_addr = 3'd0;
    reg       mux_en_r = 1'b0;

    assign mux_a0 = mux_addr[0];
    assign mux_a1 = mux_addr[1];
    assign mux_a2 = mux_addr[2];
    assign mux_en = mux_en_r;

    localparam [2:0] SCAN_RESET    = 3'd0;
    localparam [2:0] SCAN_SETTLE   = 3'd1;
    localparam [2:0] SCAN_WAIT_ADC = 3'd2;
    localparam [2:0] SCAN_WAIT_SLOT= 3'd3;
    localparam [2:0] SCAN_NEXT     = 3'd4;
    localparam [2:0] SCAN_FAULT    = 3'd5;

    reg [2:0]  scan_state = SCAN_RESET;
    reg [31:0] settle_timer = 32'd0;
    reg [31:0] slot_timer = 32'd0;
    reg [15:0] frame_buf [0:63];
    reg [15:0] frame_id = 16'd0;
    reg [15:0] snapshot_frame_id = 16'd0;
    reg        tx_snapshot_req = 1'b0;
    reg        frame_toggle = 1'b0;

    always @(posedge clk) begin
        adc_start <= 1'b0;
        tx_snapshot_req <= 1'b0;

        if (por_rst_high) begin
            mux_addr <= 3'd0;
            mux_en_r <= 1'b0;
            scan_state <= SCAN_RESET;
            settle_timer <= 32'd0;
            slot_timer <= 32'd0;
            frame_id <= 16'd0;
            snapshot_frame_id <= 16'd0;
            frame_toggle <= 1'b0;
        end else begin
            case (scan_state)
                SCAN_RESET: begin
                    mux_addr <= 3'd0;
                    mux_en_r <= 1'b1;
                    settle_timer <= 32'd0;
                    slot_timer <= 32'd0;
                    scan_state <= SCAN_SETTLE;
                end

                SCAN_SETTLE: begin
                    if (slot_timer < SLOT_CYCLES - 1)
                        slot_timer <= slot_timer + 1'b1;

                    if (settle_timer < MUX_SETTLE_CYCLES - 1) begin
                        settle_timer <= settle_timer + 1'b1;
                    end else begin
                        adc_start <= 1'b1;
                        scan_state <= SCAN_WAIT_ADC;
                    end
                end

                SCAN_WAIT_ADC: begin
                    if (slot_timer < SLOT_CYCLES - 1)
                        slot_timer <= slot_timer + 1'b1;

                    if (adc_timeout_pulse) begin
                        mux_en_r <= 1'b0;
                        scan_state <= SCAN_FAULT;
                    end else if (adc_data_ready) begin
                        // Address 000 stores Pad1..Pad8, address 001 stores
                        // Pad9..Pad16, ..., address 111 stores Pad57..Pad64.
                        frame_buf[(mux_addr * 8) + 0] <= adc_data_reg[0];
                        frame_buf[(mux_addr * 8) + 1] <= adc_data_reg[1];
                        frame_buf[(mux_addr * 8) + 2] <= adc_data_reg[2];
                        frame_buf[(mux_addr * 8) + 3] <= adc_data_reg[3];
                        frame_buf[(mux_addr * 8) + 4] <= adc_data_reg[4];
                        frame_buf[(mux_addr * 8) + 5] <= adc_data_reg[5];
                        frame_buf[(mux_addr * 8) + 6] <= adc_data_reg[6];
                        frame_buf[(mux_addr * 8) + 7] <= adc_data_reg[7];
                        scan_state <= SCAN_WAIT_SLOT;
                    end
                end

                SCAN_WAIT_SLOT: begin
                    if (slot_timer < SLOT_CYCLES - 1) begin
                        slot_timer <= slot_timer + 1'b1;
                    end else begin
                        scan_state <= SCAN_NEXT;
                    end
                end

                SCAN_NEXT: begin
                    settle_timer <= 32'd0;
                    slot_timer <= 32'd0;

                    if (mux_addr == 3'd7) begin
                        snapshot_frame_id <= frame_id;
                        frame_id <= frame_id + 1'b1;
                        tx_snapshot_req <= 1'b1;
                        frame_toggle <= ~frame_toggle;
                        mux_addr <= 3'd0;
                    end else begin
                        mux_addr <= mux_addr + 1'b1;
                    end

                    scan_state <= SCAN_SETTLE;
                end

                SCAN_FAULT: begin
                    // BUSY timeout: keep all MUX outputs disconnected until
                    // the FPGA is reconfigured or power-cycled.
                    mux_en_r <= 1'b0;
                end

                default: begin
                    mux_en_r <= 1'b0;
                    scan_state <= SCAN_RESET;
                end
            endcase
        end
    end

    assign led_blue = frame_toggle;
    assign led_red = adc_timeout_latched | frstdata_error_latched;

    // ----------------------------------------------------------------
    // 1 Mbps, 8-N-1 UART byte transmitter
    // ----------------------------------------------------------------
    reg [8:0] uart_clk_cnt = 9'd0;
    reg [3:0] uart_bit_cnt = 4'd0;
    reg       uart_busy = 1'b0;
    reg [7:0] uart_shift_data = 8'd0;
    reg       uart_out = 1'b1;
    reg [7:0] uart_tx_data = 8'd0;
    reg       uart_tx_en = 1'b0;

    always @(posedge clk) begin
        if (uart_tx_en && !uart_busy) begin
            uart_busy <= 1'b1;
            uart_clk_cnt <= 9'd0;
            uart_bit_cnt <= 4'd0;
            uart_shift_data <= uart_tx_data;
        end else if (uart_busy) begin
            if (uart_clk_cnt == BAUD_DIV - 1) begin
                uart_clk_cnt <= 9'd0;
                if (uart_bit_cnt == 4'd9)
                    uart_busy <= 1'b0;
                else
                    uart_bit_cnt <= uart_bit_cnt + 1'b1;
            end else begin
                uart_clk_cnt <= uart_clk_cnt + 1'b1;
            end
        end
    end

    always @(*) begin
        if (!uart_busy) begin
            uart_out = 1'b1;
        end else begin
            case (uart_bit_cnt)
                4'd0: uart_out = 1'b0;
                4'd1: uart_out = uart_shift_data[0];
                4'd2: uart_out = uart_shift_data[1];
                4'd3: uart_out = uart_shift_data[2];
                4'd4: uart_out = uart_shift_data[3];
                4'd5: uart_out = uart_shift_data[4];
                4'd6: uart_out = uart_shift_data[5];
                4'd7: uart_out = uart_shift_data[6];
                4'd8: uart_out = uart_shift_data[7];
                4'd9: uart_out = 1'b1;
                default: uart_out = 1'b1;
            endcase
        end
    end

    assign uart_txd = uart_out;
    wire uart_tx_done =
        uart_busy &&
        (uart_clk_cnt == BAUD_DIV - 1) &&
        (uart_bit_cnt == 4'd9);

    // ----------------------------------------------------------------
    // 136-byte frame packet sender
    // ----------------------------------------------------------------
    localparam TX_IDLE = 1'b0;
    localparam TX_SEND = 1'b1;

    reg        tx_state = TX_IDLE;
    reg [7:0]  byte_idx = 8'd0;
    reg [15:0] tx_buf [0:63];
    reg [15:0] tx_frame_id = 16'd0;
    reg [7:0]  next_tx_data;

    wire [7:0] payload_idx = byte_idx - 8'd4;
    wire [5:0] payload_word = payload_idx[6:1];
    wire       payload_byte = payload_idx[0];

    integer i;

    always @(*) begin
        if (byte_idx == 8'd0) begin
            next_tx_data = 8'hA5;
        end else if (byte_idx == 8'd1) begin
            next_tx_data = 8'h5A;
        end else if (byte_idx == 8'd2) begin
            next_tx_data = tx_frame_id[7:0];
        end else if (byte_idx == 8'd3) begin
            next_tx_data = tx_frame_id[15:8];
        end else if (byte_idx < 8'd132) begin
            if (!payload_byte)
                next_tx_data = tx_buf[payload_word][7:0];
            else
                next_tx_data = tx_buf[payload_word][15:8];
        end else begin
            case (byte_idx)
                8'd132: next_tx_data = 8'h00;
                8'd133: next_tx_data = 8'h00;
                8'd134: next_tx_data = 8'h80;
                8'd135: next_tx_data = 8'h7F;
                default: next_tx_data = 8'h00;
            endcase
        end
    end

    always @(posedge clk) begin
        uart_tx_en <= 1'b0;

        case (tx_state)
            TX_IDLE: begin
                if (tx_snapshot_req) begin
                    for (i = 0; i < 64; i = i + 1)
                        tx_buf[i] <= frame_buf[i];

                    tx_frame_id <= snapshot_frame_id;
                    byte_idx <= 8'd0;
                    tx_state <= TX_SEND;
                end
            end

            TX_SEND: begin
                if (!uart_busy && !uart_tx_en) begin
                    uart_tx_data <= next_tx_data;
                    uart_tx_en <= 1'b1;
                end

                if (uart_tx_done) begin
                    if (byte_idx == 8'd135)
                        tx_state <= TX_IDLE;
                    else
                        byte_idx <= byte_idx + 1'b1;
                end
            end

            default: begin
                byte_idx <= 8'd0;
                tx_state <= TX_IDLE;
            end
        endcase
    end

endmodule
