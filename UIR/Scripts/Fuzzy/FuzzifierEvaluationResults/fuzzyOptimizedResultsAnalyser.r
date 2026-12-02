library(dplyr)
library(ggplot2)
library(plotly)
library(stringr)

# Function to retrieve the data files
collectData <- function(prefix = "from") {
    # From the working directory
    localPath <- getwd()
    
    # Detect all csv files beginning by the corresponding suffix
    l <- list.files(path=localPath, pattern = paste0(prefix, "*"))
    l <- l[endsWith(l, ".csv")]
    
    # Form all the paths to the csv, register source, extract them 
    lpath <- lapply(l, function(x) paste0(localPath, "/", x))
    df <- lapply(lpath, function(x) read.csv(x, stringsAsFactors = T))
    names(df) <- as.vector(l)
    
    # Return the different dataframe
    return (df)
}

# Function to plot as a barplot the results
plotAsBarplot <- function(df, mode = "NNACC", title = "and 95% Error Margin for all methods.") {
    df <- bind_rows(df) # Copy
    # Select NNACC or RMSE
    if (mode == "NNACC") {
        df$y_mean <- df$NNACC_mean
        df$y_std <- df$NNACC_std
    } else {
        df$y_mean <- df$RMSE_mean
        df$y_std <- df$RMSE_std
    }
    
    # Plot the results
    ggplotly(
        # Compute error margin on the fly
        ggplot(df,
            aes(x=X, y = y_mean, ymin=y_mean-1.96*y_std/sqrt(N), ymax=y_mean+1.96*y_std/sqrt(N))
        ) +
            # Plot
            geom_pointrange(aes(colour = X)) +
            geom_errorbar(aes(colour = X), width = .5) +
            
            # Per k
            facet_grid(rows = vars(K), scales = "free_y") + 
            
            # Labs and themes
            labs(title = paste(mode,title), subtitle = paste0("Sample Size N=", df$N[1])) +
            ylab(paste(mode,"per threshold K")) +
            xlab("Method") +
            theme(axis.text.x = element_text(size = 7, angle = 20))
    )
}

#### If __name__ == "__main__": ####
if (sys.nframe() == 0){
    ##### Collect the data ####
    df_original <- collectData()
    df <- bind_rows(df_original)

    # Plot
    plotAsBarplot(df, "NNACC")
    plotAsBarplot(df, "RMSE")
}
    
    