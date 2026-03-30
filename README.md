flowchart TD

    %% Nodes
    A([Start]):::start --> B[Read Video Dataset]:::data
    B --> C[Extract Frames from Videos]:::process
    C --> D[Implement Raster Scan]:::process
    D --> E[Localise OD in RF Images]:::process

    E --> F[Test Accuracy using DRIVE Dataset]:::test
    F --> G[Calculate Accuracy]:::result

    G --> H[Apply Gaussian Blur]:::process
    H --> I[Train YOLO Model]:::model
    I --> J[Localise OD & Find Center in RF Video Dataset]:::process

    J --> K[Test Model using IDRiD Dataset]:::test
    K --> L[Calculate Accuracy]:::result

    L --> M[Find Diameter of Vessels]:::analysis
    M --> N[Find Pulse using EVM]:::analysis
    N --> O[Implement XAI on Developed Model]:::xai

    O --> P([End]):::end

    %% Styles
    classDef start fill:#4CAF50,stroke:#2E7D32,color:#fff,stroke-width:2px;
    classDef end fill:#E53935,stroke:#B71C1C,color:#fff,stroke-width:2px;

    classDef data fill:#1E88E5,stroke:#0D47A1,color:#fff;
    classDef process fill:#42A5F5,stroke:#1565C0,color:#fff;
    classDef model fill:#8E24AA,stroke:#4A148C,color:#fff;

    classDef test fill:#FB8C00,stroke:#E65100,color:#fff;
    classDef result fill:#FDD835,stroke:#F9A825,color:#000;

    classDef analysis fill:#00897B,stroke:#004D40,color:#fff;
    classDef xai fill:#6D4C41,stroke:#3E2723,color:#fff;# AutomatedEyeSurgery